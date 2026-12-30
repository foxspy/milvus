// Licensed to the LF AI & Data foundation under one
// or more contributor license agreements. See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership. The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

package compactor

import (
	"context"
	"fmt"
	"io"
	"testing"

	"github.com/apache/arrow/go/v17/arrow/array"
	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/allocator"
	"github.com/milvus-io/milvus/internal/compaction"
	binlogio "github.com/milvus-io/milvus/internal/flushcommon/io"
	"github.com/milvus-io/milvus/internal/metastore/kv/binlog"
	"github.com/milvus-io/milvus/internal/storage"
	"github.com/milvus-io/milvus/pkg/v3/common"
	"github.com/milvus-io/milvus/pkg/v3/objectstorage"
	"github.com/milvus-io/milvus/pkg/v3/proto/clusteringpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/datapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/indexpb"
	"github.com/milvus-io/milvus/pkg/v3/util/clusterutil"
	"github.com/milvus-io/milvus/pkg/v3/util/metautil"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
)

type collectingRecordWriter struct {
	schema *schemapb.CollectionSchema
	rows   [][2]any
}

func (w *collectingRecordWriter) Write(r storage.Record) error {
	storeCol := r.Column(101).(*array.Int64)
	pkCol := r.Column(100).(*array.String)
	for i := 0; i < r.Len(); i++ {
		w.rows = append(w.rows, [2]any{storeCol.Value(i), pkCol.Value(i)})
	}
	return nil
}

func (w *collectingRecordWriter) GetWrittenUncompressed() uint64 { return 0 }
func (w *collectingRecordWriter) Close() error                   { return nil }

func scalarClusterCompositeTestSchema() *schemapb.CollectionSchema {
	return &schemapb.CollectionSchema{
		Name: "scalar_cluster_composite_test",
		Fields: []*schemapb.FieldSchema{
			{FieldID: common.RowIDField, Name: common.RowIDFieldName, DataType: schemapb.DataType_Int64},
			{FieldID: common.TimeStampField, Name: common.TimeStampFieldName, DataType: schemapb.DataType_Int64},
			{
				FieldID:      100,
				Name:         "id",
				DataType:     schemapb.DataType_VarChar,
				IsPrimaryKey: true,
				TypeParams:   []*commonpb.KeyValuePair{{Key: common.MaxLengthKey, Value: "64"}},
			},
			{
				FieldID:         101,
				Name:            "store_id",
				DataType:        schemapb.DataType_Int64,
				Nullable:        false,
				IsClusteringKey: true,
			},
			{
				FieldID:    102,
				Name:       "vec",
				DataType:   schemapb.DataType_FloatVector,
				TypeParams: []*commonpb.KeyValuePair{{Key: common.DimKey, Value: "4"}},
			},
		},
	}
}

func TestCompositeExternalSorterInMemoryAndMultiRunSpill(t *testing.T) {
	paramtable.Init()
	pathCfg := &paramtable.Get().LocalStorageCfg.Path
	oldPath := pathCfg.SwapTempValue(t.TempDir())
	defer pathCfg.SwapTempValue(oldPath)

	schema := scalarClusterCompositeTestSchema()
	sortBy := []int64{101, 100}

	for _, tc := range []struct {
		name        string
		runMaxBytes uint64
		totalRows   int
	}{
		{name: "single_run_in_memory", runMaxBytes: 8 << 20, totalRows: 40},
		{name: "multi_run_hierarchical_spill", runMaxBytes: 256, totalRows: 60},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := context.Background()
			sorter := newCompositeExternalSorter(schema, sortBy, tc.runMaxBytes)
			defer sorter.Cleanup()

			var vals []*storage.Value
			for i := tc.totalRows - 1; i >= 0; i-- {
				pk := fmt.Sprintf("pk-%04d", (i*7)%tc.totalRows)
				storeID := int64((i * 3) % 9)
				vals = append(vals, &storage.Value{
					PK:        storage.NewVarCharPrimaryKey(pk),
					Timestamp: int64(1000 + i),
					Value: map[int64]any{
						common.RowIDField:     int64(i),
						common.TimeStampField: int64(1000 + i),
						100:                   pk,
						101:                   storeID,
						102:                   []float32{float32(i), 0, 0, 1},
					},
				})
			}
			rec, err := storage.ValueSerializer(vals, schema)
			require.NoError(t, err)
			require.NoError(t, sorter.Write(ctx, rec))
			rec.Release()

			if tc.runMaxBytes <= 256 {
				require.Greater(t, len(sorter.runPaths), defaultCompositeMergeFanInCap)
			} else {
				require.Empty(t, sorter.runPaths)
			}
			spillDir := sorter.spillDir

			collector := &collectingRecordWriter{schema: schema}
			require.NoError(t, sorter.Finish(ctx, collector, 4096))
			require.Len(t, collector.rows, tc.totalRows)
			if spillDir != "" {
				require.NoDirExists(t, spillDir)
			}

			for i := 1; i < len(collector.rows); i++ {
				prevStore, curStore := collector.rows[i-1][0].(int64), collector.rows[i][0].(int64)
				prevPK, curPK := collector.rows[i-1][1].(string), collector.rows[i][1].(string)
				require.True(t, prevStore < curStore || (prevStore == curStore && prevPK < curPK),
					"row %d (%d, %s) not sorted after (%d, %s)", i, curStore, curPK, prevStore, prevPK)
			}
		})
	}
}

func TestScalarClusterShuffleAndMixForceMergeCompositeSort(t *testing.T) {
	paramtable.Init()
	pathCfg := &paramtable.Get().LocalStorageCfg.Path
	oldPath := pathCfg.SwapTempValue(t.TempDir())
	defer pathCfg.SwapTempValue(oldPath)

	ctx := context.Background()
	root := t.TempDir()
	cfg := &indexpb.StorageConfig{StorageType: "local", RootPath: root}
	cm := storage.NewLocalChunkManager(objectstorage.RootPath(root))
	bio := binlogio.NewBinlogIO(cm)
	params := compaction.GenParams()
	params.StorageVersion = storage.StorageV2
	params.StorageConfig = cfg
	params.UseMergeSort = true
	params.MaxSegmentMergeSort = 30

	schema := scalarClusterCompositeTestSchema()

	writeUnsortedSeg := func(segID int64, level datapb.SegmentLevel, groupID int64, snapVer int64, rows [][2]any) *datapb.CompactionSegmentBinlogs {
		w, err := storage.NewBinlogRecordWriter(
			ctx, 1, 2, segID, schema, allocator.NewLocalAllocator(segID*100, segID*100+90), 1<<20, int64(len(rows)),
			storage.WithVersion(storage.StorageV2),
			storage.WithStorageConfig(cfg),
			storage.WithUploader(cm.MultiWrite),
		)
		require.NoError(t, err)
		vals := make([]*storage.Value, 0, len(rows))
		for idx, item := range rows {
			pk := item[1].(string)
			storeID := item[0].(int64)
			vals = append(vals, &storage.Value{
				PK:        storage.NewVarCharPrimaryKey(pk),
				Timestamp: int64(2000 + idx),
				Value: map[int64]any{
					common.RowIDField:     int64(idx + 1),
					common.TimeStampField: int64(2000 + idx),
					100:                   pk,
					101:                   storeID,
					102:                   []float32{1, 2, 3, 4},
				},
			})
		}
		rec, err := storage.ValueSerializer(vals, schema)
		require.NoError(t, err)
		require.NoError(t, w.Write(rec))
		rec.Release()
		require.NoError(t, w.Close())
		flds, _, _, mf, _ := w.GetLogs()
		seg := &datapb.CompactionSegmentBinlogs{
			CollectionID:           1,
			PartitionID:            2,
			SegmentID:              segID,
			InsertChannel:          "ch",
			StorageVersion:         storage.StorageV2,
			Level:                  level,
			ClusterGroupId:         groupID,
			ClusterSnapshotVersion: snapVer,
			IsSorted:               false,
			IsSortedByNamespace:    false,
			FieldBinlogs:           storage.SortFieldBinlogs(flds),
			Manifest:               mf,
		}
		require.NoError(t, binlog.CompressFieldBinlogs(seg.FieldBinlogs))
		return seg
	}

	assertSegmentCompositeSorted := func(s *datapb.CompactionSegment) int {
		require.False(t, s.GetIsSorted())
		require.True(t, s.GetIsSortedByNamespace())
		bin := &datapb.CompactionSegmentBinlogs{
			CollectionID:           1,
			PartitionID:            2,
			SegmentID:              s.GetSegmentID(),
			InsertChannel:          "ch",
			Level:                  datapb.SegmentLevel_L2,
			StorageVersion:         storage.StorageV2,
			Manifest:               s.GetManifest(),
			FieldBinlogs:           s.GetInsertLogs(),
			ClusterGroupId:         s.GetClusterGroupId(),
			ClusterSnapshotVersion: s.GetClusterSnapshotVersion(),
		}
		require.NoError(t, binlog.DecompressCompactionBinlogsWithRootPath(root, []*datapb.CompactionSegmentBinlogs{bin}))
		rr, _, err := newCompactionSegmentRecordReader(ctx, bin, schema, cfg,
			storage.WithStorageConfig(cfg), storage.WithVersion(storage.StorageV2), storage.WithDownloader(cm.MultiRead))
		require.NoError(t, err)
		defer rr.Close()

		var count int
		var prevStore int64
		var prevPK string
		hasPrev := false
		for {
			r, err := rr.Next()
			if err == io.EOF {
				break
			}
			require.NoError(t, err)
			stores := r.Column(101).(*array.Int64)
			pks := r.Column(100).(*array.String)
			for i := 0; i < r.Len(); i++ {
				st, pk := stores.Value(i), pks.Value(i)
				if hasPrev {
					require.True(t, prevStore < st || (prevStore == st && prevPK < pk),
						"segment %d out of [store_id, pk] order: (%d,%s) after (%d,%s)", s.GetSegmentID(), st, pk, prevStore, prevPK)
				}
				prevStore, prevPK, hasPrev = st, pk, true
				count++
			}
		}
		return count
	}

	// 1. Unsorted L1 segment from Reimport Table With Iterator (insert + flush) -> ClusterShuffleCompaction -> [store_id, pk]-sorted L2.
	scope := &clusteringpb.ClusterScope{CollectionId: 1, PartitionId: 2, Channel: "ch", FieldId: 101}
	r1 := &clusteringpb.ScalarGroupRange{
		GroupId:    501,
		UpperBound: &schemapb.ValueField{Data: &schemapb.ValueField_LongData{LongData: 10}},
	}
	r2 := &clusteringpb.ScalarGroupRange{
		GroupId:      502,
		LowerBound:   &schemapb.ValueField{Data: &schemapb.ValueField_LongData{LongData: 10}},
		IncludeLower: true,
	}
	snapMeta := &clusteringpb.ClusterStatsSnapshot{
		FormatVersion:  clusterutil.SnapshotFormatVersion,
		Version:        1,
		AnalyzeVersion: 1,
		Scope:          scope,
		DataType:       schemapb.DataType_Int64,
		Groups: []*clusteringpb.GroupState{
			{GroupId: 501, ScalarRange: r1},
			{GroupId: 502, ScalarRange: r2},
		},
		Spec: &clusteringpb.ClusterStatsSnapshot_Scalar{
			Scalar: &clusteringpb.ScalarClusterSpec{Ranges: []*clusteringpb.ScalarGroupRange{r1, r2}},
		},
	}
	snap, err := clusterutil.NewSnapshot(snapMeta)
	require.NoError(t, err)
	snapBytes, err := snap.MarshalBinary()
	require.NoError(t, err)
	snapPath := metautil.BuildClusterStatsSnapshotAttemptPath(root, 1, 2, "ch", 101, 1, 1, "a1")
	require.NoError(t, cm.Write(ctx, snapPath, snapBytes))
	ref := &clusteringpb.ClusterSnapshotRef{Scope: scope, Version: 1, Path: snapPath}

	unsortedL1 := writeUnsortedSeg(11, datapb.SegmentLevel_L1, 0, 0, [][2]any{
		{int64(25), "pk-c"}, {int64(5), "pk-z"}, {int64(15), "pk-b"},
		{int64(5), "pk-a"}, {int64(25), "pk-a"}, {int64(2), "pk-m"},
	})
	shufflePlan := &datapb.CompactionPlan{
		PlanID:                 9001,
		Type:                   datapb.CompactionType_ClusterShuffleCompaction,
		Channel:                "ch",
		ClusteringKeyField:     101,
		Schema:                 schema,
		MaxSize:                1 << 20,
		MaxSegmentRows:         100,
		TotalRows:              6,
		PreAllocatedSegmentIDs: &datapb.IDRange{Begin: 200, End: 210},
		PreAllocatedLogIDs:     &datapb.IDRange{Begin: 20000, End: 20200},
		RouteSnapshot:          ref,
		SegmentBinlogs:         []*datapb.CompactionSegmentBinlogs{unsortedL1},
	}
	shuffleRes, err := NewClusterShuffleCompactionTask(ctx, bio, shufflePlan, params).Compact()
	require.NoError(t, err)
	require.Len(t, shuffleRes.GetSegments(), 2)
	totalRows := 0
	for _, s := range shuffleRes.GetSegments() {
		totalRows += assertSegmentCompositeSorted(s)
	}
	require.Equal(t, 6, totalRows)

	// 2. Pre-upgrade unsorted L2 segment -> Force Merge (MixCompaction) -> [store_id, pk]-sorted L2.
	preUpgradeUnsortedL2 := writeUnsortedSeg(21, datapb.SegmentLevel_L2, 501, 1, [][2]any{
		{int64(8), "pk-9"}, {int64(3), "pk-5"}, {int64(8), "pk-1"}, {int64(1), "pk-7"}, {int64(3), "pk-2"},
	})
	mixPlan := &datapb.CompactionPlan{
		PlanID:                 9002,
		Type:                   datapb.CompactionType_MixCompaction,
		Channel:                "ch",
		ClusteringKeyField:     101,
		Schema:                 schema,
		MaxSize:                8 << 20,
		TotalRows:              5,
		PreAllocatedSegmentIDs: &datapb.IDRange{Begin: 300, End: 310},
		PreAllocatedLogIDs:     &datapb.IDRange{Begin: 30000, End: 30200},
		SegmentBinlogs:         []*datapb.CompactionSegmentBinlogs{preUpgradeUnsortedL2},
	}
	mixRes, err := NewMixCompactionTask(ctx, bio, cm, mixPlan, params, []int64{101, 100}).Compact()
	require.NoError(t, err)
	require.Len(t, mixRes.GetSegments(), 1)
	require.Equal(t, 5, assertSegmentCompositeSorted(mixRes.GetSegments()[0]))
}
