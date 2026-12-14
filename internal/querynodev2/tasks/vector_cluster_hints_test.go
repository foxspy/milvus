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

package tasks

import (
	"context"
	"testing"

	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus-proto/go-api/v3/commonpb"
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	mock_segcore "github.com/milvus-io/milvus/internal/mocks/util/mock_segcore"
	"github.com/milvus-io/milvus/internal/querynodev2/segments"
	"github.com/milvus-io/milvus/internal/util/cgo"
	"github.com/milvus-io/milvus/internal/views/qviews"
	"github.com/milvus-io/milvus/pkg/v3/proto/clusteringpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/querypb"
	"github.com/milvus-io/milvus/pkg/v3/util/merr"
)

func clusterMember(t *testing.T, ctx context.Context, queries ...*clusteringpb.VectorQueryClusterHint) *SearchTask {
	t.Helper()
	task := newGroupMember(ctx, int64(len(queries)))
	task.req.Req.Nq = int64(len(queries))
	task.req.Req.FieldId = 100
	task.req.Req.MetricType = "L2"
	values := make([][]byte, len(queries))
	for i := range values {
		values[i] = []byte{0, 0, 0, 0}
	}
	task.placeholderGroup, _ = proto.Marshal(&commonpb.PlaceholderGroup{
		Placeholders: []*commonpb.PlaceholderValue{{
			Tag:    "$0",
			Type:   commonpb.PlaceholderType_FloatVector,
			Values: values,
		}},
	})
	task.req.VectorClusterHints = map[int64]*clusteringpb.VectorSegmentSearchHints{
		1: {SnapshotVersion: 7, ClusterGroupId: 19, FieldId: 100, NumRows: 80, Queries: queries},
	}
	return task
}

func TestClusterHintsSurviveCanceledOwnerRegroup(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	owner := clusterMember(t, ctx, &clusteringpb.VectorQueryClusterHint{
		Mode:       clusteringpb.VectorQueryClusterHint_HINT_MODE_CLUSTER_LIST,
		ClusterIds: []int32{17},
	})
	empty := clusterMember(t, context.Background(), &clusteringpb.VectorQueryClusterHint{
		Mode: clusteringpb.VectorQueryClusterHint_HINT_MODE_PRUNED_EMPTY,
	})
	normal := clusterMember(t, context.Background(),
		&clusteringpb.VectorQueryClusterHint{Mode: clusteringpb.VectorQueryClusterHint_HINT_MODE_UNCONSTRAINED_FALLBACK},
		&clusteringpb.VectorQueryClusterHint{Mode: clusteringpb.VectorQueryClusterHint_HINT_MODE_CLUSTER_LIST, ClusterIds: []int32{99, 12}},
	)
	require.True(t, owner.Merge(empty))
	require.True(t, owner.Merge(normal))
	require.Len(t, owner.combinedClusterHints()[1].Queries, 4)
	cancel()
	next, dropped, _ := owner.PruneCanceled()
	require.Equal(t, 1, dropped)
	surviving := next.(*SearchTask)
	require.Same(t, empty, surviving)
	hints := surviving.combinedClusterHints()[1]
	require.Len(t, hints.Queries, 3)
	require.Equal(t, clusteringpb.VectorQueryClusterHint_HINT_MODE_PRUNED_EMPTY, hints.Queries[0].GetMode())
	require.Empty(t, hints.Queries[0].ClusterIds)
	require.Equal(t, clusteringpb.VectorQueryClusterHint_HINT_MODE_UNCONSTRAINED_FALLBACK, hints.Queries[1].GetMode())
	require.Equal(t, clusteringpb.VectorQueryClusterHint_HINT_MODE_CLUSTER_LIST, hints.Queries[2].GetMode())
	require.Equal(t, []int32{99, 12}, hints.Queries[2].ClusterIds)
	require.Equal(t, []int64{1, 2}, surviving.originNqs)
	require.NoError(t, surviving.combinePlaceHolderGroups())
	var ph commonpb.PlaceholderGroup
	require.NoError(t, proto.Unmarshal(surviving.placeholderGroup, &ph))
	require.Len(t, ph.Placeholders[0].Values, 3)
}

func TestClusterHintsRejectDifferentViewAndMalformedMissing(t *testing.T) {
	a := clusterMember(t, context.Background(), &clusteringpb.VectorQueryClusterHint{
		Mode: clusteringpb.VectorQueryClusterHint_HINT_MODE_PRUNED_EMPTY,
	})
	b := clusterMember(t, context.Background(), &clusteringpb.VectorQueryClusterHint{
		Mode: clusteringpb.VectorQueryClusterHint_HINT_MODE_PRUNED_EMPTY,
	})
	b.req.VectorClusterHints[1].SnapshotVersion++
	require.False(t, a.Merge(b))
	b.req.VectorClusterHints[1].SnapshotVersion--
	b.req.VectorClusterHints[1].Queries[0] = &clusteringpb.VectorQueryClusterHint{
		Mode:       clusteringpb.VectorQueryClusterHint_HINT_MODE_UNCONSTRAINED_FALLBACK,
		ClusterIds: []int32{7},
	}
	require.False(t, a.Merge(b))

	// Strict req.Topk equality is required whenever cluster hints are present (Doc-04 §3.3).
	c := clusterMember(t, context.Background(), &clusteringpb.VectorQueryClusterHint{
		Mode: clusteringpb.VectorQueryClusterHint_HINT_MODE_PRUNED_EMPTY,
	})
	c.topk = a.topk + 1
	c.originTopks = []int64{c.topk}
	c.req.Req.Topk = c.topk
	require.False(t, a.Merge(c))
}

func TestExecuteClusterMergedOriginalQueriesAndCancellation(t *testing.T) {
	const rows, topk, group = 32, 5, 19
	ts := setupTestSegments(t, 2, rows, setupOpts{SkipSearchReq: true})
	defer ts.cleanup()
	decode := func(task *SearchTask) *schemapb.SearchResultData {
		result := task.SearchResult()
		require.NotNil(t, result)
		if result.GetResultData() != nil {
			return result.GetResultData()
		}
		data := &schemapb.SearchResultData{}
		require.NoError(t, proto.Unmarshal(result.GetSlicedBlob(), data))
		return data
	}
	requests := make([]*querypb.SearchRequest, 2)
	want := make([]*schemapb.SearchResultData, 2)
	for i, nq := range []int64{1, 2} {
		req, err := mock_segcore.GenQueryRequest(ts.collection.GetCCollection(), ts.segIDs, nq, topk, testCollectionID)
		require.NoError(t, err)
		var plan planpb.PlanNode
		require.NoError(t, proto.Unmarshal(req.GetReq().GetSerializedExprPlan(), &plan))
		req.Req.FieldId = plan.GetVectorAnns().GetFieldId()
		req.VectorClusterHints = make(map[int64]*clusteringpb.VectorSegmentSearchHints)
		for j, segmentID := range ts.segIDs {
			loadInfo := ts.segs[j].LoadInfo()
			loadInfo.ClusterGroupId = group
			require.Equal(t, int64(rows), loadInfo.GetNumOfRows())
			queries := make([]*clusteringpb.VectorQueryClusterHint, nq)
			for q := range queries {
				queries[q] = &clusteringpb.VectorQueryClusterHint{
					Mode: clusteringpb.VectorQueryClusterHint_HINT_MODE_PRUNED_EMPTY,
				}
			}
			if i == j {
				queries[0].Mode = clusteringpb.VectorQueryClusterHint_HINT_MODE_CLUSTER_LIST
				queries[0].ClusterIds = []int32{111}
			}
			req.VectorClusterHints[segmentID] = &clusteringpb.VectorSegmentSearchHints{
				SnapshotVersion: 7,
				ClusterGroupId:  group,
				FieldId:         req.Req.FieldId,
				NumRows:         rows,
				Queries:         queries,
			}
		}
		requests[i] = proto.Clone(req).(*querypb.SearchRequest)
		standalone := NewSearchTask(context.Background(), ts.collection, ts.manager, req, 1)
		require.NoError(t, standalone.Execute())
		want[i] = decode(standalone)
	}
	require.Equal(t, []int64{topk}, want[0].GetTopks())
	require.Equal(t, []int64{topk, 0}, want[1].GetTopks())

	ctx, cancel := context.WithCancel(context.Background())
	owner := NewSearchTask(ctx, ts.collection, ts.manager, proto.Clone(requests[0]).(*querypb.SearchRequest), 1)
	first := NewSearchTask(context.Background(), ts.collection, ts.manager, requests[0], 1)
	second := NewSearchTask(context.Background(), ts.collection, ts.manager, requests[1], 1)
	require.True(t, owner.Merge(first))
	require.True(t, owner.Merge(second))
	cancel()
	next, dropped, err := owner.PruneCanceled()
	require.ErrorIs(t, err, context.Canceled)
	require.Equal(t, 1, dropped)
	require.Same(t, first, next)
	require.NoError(t, first.Execute())
	for i, task := range []*SearchTask{first, second} {
		got := decode(task)
		require.Equal(t, want[i].GetNumQueries(), got.GetNumQueries())
		require.Equal(t, want[i].GetTopks(), got.GetTopks())
		require.True(t, proto.Equal(want[i].GetIds(), got.GetIds()))
		require.Equal(t, want[i].GetScores(), got.GetScores())
	}

	// Verify production QueryView pinned-task merging (NewSearchTaskOnPinnedView):
	// tasks on the exact same QueryViewKey + Collection + physical Segment instances merge
	// (independent of handle slice ordering) and produce identical results, while different
	// QueryViewKeys or unpinned tasks are strictly rejected.
	viewV1 := qviews.QueryViewKey{
		ShardID: qviews.ShardID{ReplicaID: 1, VChannel: "v1"},
		QueryViewVersion: qviews.QueryViewVersion{
			DataVersion:  qviews.DataVersion{StreamingVersion: 10, CompactVersion: 2},
			QueryVersion: 1,
		},
	}
	viewV2 := viewV1
	viewV2.QueryViewVersion.QueryVersion = 2

	selectedForward := []segments.Segment{ts.segs[0], ts.segs[1]}
	selectedReversed := []segments.Segment{ts.segs[1], ts.segs[0]}

	pinned1 := NewSearchTaskOnPinnedView(
		context.Background(), viewV1, ts.collection, selectedForward,
		proto.Clone(requests[0]).(*querypb.SearchRequest), 1,
	)
	pinned2 := NewSearchTaskOnPinnedView(
		context.Background(), viewV1, ts.collection, selectedReversed,
		proto.Clone(requests[1]).(*querypb.SearchRequest), 1,
	)
	pinnedDiffView := NewSearchTaskOnPinnedView(
		context.Background(), viewV2, ts.collection, selectedForward,
		proto.Clone(requests[1]).(*querypb.SearchRequest), 1,
	)
	unpinnedLegacy := NewSearchTask(
		context.Background(), ts.collection, ts.manager,
		proto.Clone(requests[1]).(*querypb.SearchRequest), 1,
	)

	require.True(t, pinned1.CanMerge())
	require.False(t, pinned1.Merge(pinnedDiffView), "different QueryViewVersion must never merge")
	require.False(t, pinned1.Merge(unpinnedLegacy), "pinned QueryView task must never merge with unpinned legacy task")
	require.True(t, pinned1.Merge(pinned2), "same QueryViewKey + same physical Segment instances must merge")
	require.NoError(t, pinned1.Execute())
	for i, task := range []*SearchTask{pinned1, pinned2} {
		got := decode(task)
		require.Equal(t, want[i].GetNumQueries(), got.GetNumQueries())
		require.Equal(t, want[i].GetTopks(), got.GetTopks())
		require.True(t, proto.Equal(want[i].GetIds(), got.GetIds()))
		require.Equal(t, want[i].GetScores(), got.GetScores())
	}
}

func TestPinnedViewUnhintedSearchTaskRejectsMismatchedTTLAndConsistency(t *testing.T) {
	ts := setupTestSegments(t, 1, 16, setupOpts{SkipSearchReq: true})
	defer ts.cleanup()

	baseReq, err := mock_segcore.GenQueryRequest(ts.collection.GetCCollection(), ts.segIDs, 1, 5, testCollectionID)
	require.NoError(t, err)
	baseReq.VectorClusterHints = nil
	baseReq.Req.CollectionTtlTimestamps = 1000
	baseReq.Req.EntityTtlPhysicalTime = 5000
	baseReq.Req.ConsistencyLevel = commonpb.ConsistencyLevel_Strong

	viewKey := qviews.QueryViewKey{
		ShardID: qviews.ShardID{ReplicaID: 1, VChannel: "v1"},
		QueryViewVersion: qviews.QueryViewVersion{
			DataVersion:  qviews.DataVersion{StreamingVersion: 3, CompactVersion: 1},
			QueryVersion: 1,
		},
	}
	selected := []segments.Segment{ts.segs[0]}
	newTask := func(mutate func(*querypb.SearchRequest)) *SearchTask {
		cloned := proto.Clone(baseReq).(*querypb.SearchRequest)
		if mutate != nil {
			mutate(cloned)
		}
		return NewSearchTaskOnPinnedView(context.Background(), viewKey, ts.collection, selected, cloned, 1)
	}

	// Mismatched CollectionTtlTimestamps must NOT merge.
	owner1 := newTask(nil)
	diffCollTTL := newTask(func(r *querypb.SearchRequest) {
		r.Req.CollectionTtlTimestamps = 2000
	})
	require.False(t, owner1.Merge(diffCollTTL))

	// Mismatched EntityTtlPhysicalTime must NOT merge.
	diffEntityTTL := newTask(func(r *querypb.SearchRequest) {
		r.Req.EntityTtlPhysicalTime = 6000
	})
	require.False(t, owner1.Merge(diffEntityTTL))

	// Mismatched ConsistencyLevel must NOT merge.
	diffConsistency := newTask(func(r *querypb.SearchRequest) {
		r.Req.ConsistencyLevel = commonpb.ConsistencyLevel_Bounded
	})
	require.False(t, owner1.Merge(diffConsistency))

	// Matching TTL cutoffs and ConsistencyLevel on unhinted pinned-view tasks still merge cleanly.
	sameAttrs := newTask(nil)
	require.True(t, owner1.Merge(sameAttrs))
}

func TestCGOAsyncNilCFutureFailsSafelyWithoutSIGSEGV(t *testing.T) {
	fut := cgo.Async(context.Background(), func() cgo.CFuturePtr {
		return nil
	})
	defer fut.Release()

	fut.BlockUntilReady()
	ptr, err := fut.BlockAndLeakyGet()
	require.Nil(t, ptr)
	require.Error(t, err)
	require.True(t, merr.IsSegcoreAllocationFailure(err))
	require.Contains(t, err.Error(), "nil CFuture returned by CGO")

	// Double-consume still enforces the single-consume lifecycle invariant.
	_, secondErr := fut.BlockAndLeakyGet()
	require.ErrorIs(t, secondErr, merr.ErrServiceInternal)
}
