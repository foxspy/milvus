//go:build test && dynamic

package viewquery

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus/internal/querynodev2/qnview"
	"github.com/milvus-io/milvus/internal/querynodev2/segments"
	"github.com/milvus-io/milvus/internal/views/qviews"
	"github.com/milvus-io/milvus/pkg/v3/proto/clusteringpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/querypb"
	"github.com/milvus-io/milvus/pkg/v3/proto/streamingpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
)

func TestDirectSegmentTaskExecutorSearchBuildsHistoricalRequestFromHandles(t *testing.T) {
	runner := &fakeSearchTaskRunner{result: &internalpb.SearchResults{NumQueries: 10}}
	executor := NewDirectSegmentTaskExecutorForTest(100, runner, &fakeQueryTaskRunner{})
	legacyReq := &internalpb.SearchRequest{CollectionID: 10, MvccTimestamp: 99}
	mvcc := &viewpb.QueryPlanMVCC{GrowingTimetick: 101, TransformingTimetick: 99}
	tasks := []qnview.QNSearchSegmentTask{
		{Handle: fakeSealedSegmentHandle{id: 1, segment: fakeReadableSegment{id: 1, vchannel: "v1"}}, Request: legacyReq, MVCC: mvcc, Options: &viewpb.SearchExecutionOptions{FilterOnly: true, EnableExprCache: true}},
		{Handle: fakeSealedSegmentHandle{id: 2, segment: fakeReadableSegment{id: 2, vchannel: "v1"}}, Request: legacyReq, MVCC: mvcc},
	}

	result, err := executor.Search(context.Background(), tasks)

	require.NoError(t, err)
	assert.Same(t, runner.result, result)
	require.NotNil(t, runner.req)
	assert.True(t, runner.req.GetFilterOnly())
	assert.True(t, runner.req.GetEnableExprCache())
	assert.Equal(t, querypb.DataScope_Historical, runner.req.GetScope())
	assert.Equal(t, []int64{1, 2}, runner.req.GetSegmentIDs())
	assert.Equal(t, []string{"v1"}, runner.req.GetDmlChannels())
	assert.Same(t, legacyReq, runner.req.GetReq())
	assert.Equal(t, uint64(99), runner.req.GetReq().GetMvccTimestamp())
	assert.Equal(t, int64(100), runner.serverID)
	require.Len(t, runner.segments, 2)
}

func TestDirectSegmentTaskExecutorSearchRejectsUnreadableSegment(t *testing.T) {
	executor := NewDirectSegmentTaskExecutorForTest(100, &fakeSearchTaskRunner{}, &fakeQueryTaskRunner{})
	tasks := []qnview.QNSearchSegmentTask{
		{Handle: fakeSealedSegmentHandle{id: 1, segment: fakeTransformOnlySegment{id: 1}}, Request: &internalpb.SearchRequest{}, MVCC: &viewpb.QueryPlanMVCC{}},
	}

	_, err := executor.Search(context.Background(), tasks)

	require.Error(t, err)
}

func TestDirectSegmentTaskExecutorQueryBuildsHistoricalRequestFromHandles(t *testing.T) {
	runner := &fakeQueryTaskRunner{result: &internalpb.RetrieveResults{AllRetrieveCount: 10}}
	executor := NewDirectSegmentTaskExecutorForTest(100, &fakeSearchTaskRunner{}, runner)
	legacyReq := &internalpb.RetrieveRequest{CollectionID: 10}
	mvcc := &viewpb.QueryPlanMVCC{GrowingTimetick: 101, TransformingTimetick: 99}
	tasks := []qnview.QNQuerySegmentTask{
		{Handle: fakeSealedSegmentHandle{id: 1, segment: fakeReadableSegment{id: 1, vchannel: "v1"}}, Request: legacyReq, MVCC: mvcc},
		{Handle: fakeSealedSegmentHandle{id: 2, segment: fakeReadableSegment{id: 2, vchannel: "v1"}}, Request: legacyReq, MVCC: mvcc},
	}

	result, err := executor.Query(context.Background(), tasks)

	require.NoError(t, err)
	assert.Same(t, runner.result, result)
	require.NotNil(t, runner.req)
	assert.Equal(t, querypb.DataScope_Historical, runner.req.GetScope())
	assert.Equal(t, []int64{1, 2}, runner.req.GetSegmentIDs())
	assert.Equal(t, []string{"v1"}, runner.req.GetDmlChannels())
	assert.Equal(t, uint64(99), runner.req.GetReq().GetMvccTimestamp())
	assert.Equal(t, int64(100), runner.serverID)
	require.Len(t, runner.segments, 2)
}

func TestDirectSegmentTaskExecutorQueryRejectsUnreadableSegment(t *testing.T) {
	executor := NewDirectSegmentTaskExecutorForTest(100, &fakeSearchTaskRunner{}, &fakeQueryTaskRunner{})
	tasks := []qnview.QNQuerySegmentTask{
		{Handle: fakeSealedSegmentHandle{id: 1, segment: fakeTransformOnlySegment{id: 1}}, Request: &internalpb.RetrieveRequest{}, MVCC: &viewpb.QueryPlanMVCC{}},
	}

	_, err := executor.Query(context.Background(), tasks)

	require.Error(t, err)
}

type fakeSearchTaskRunner struct {
	collection    *segments.Collection
	segments      []segments.Segment
	req           *querypb.SearchRequest
	serverID      int64
	pinnedViewKey *qviews.QueryViewKey
	result        *internalpb.SearchResults
	err           error
}

func (r *fakeSearchTaskRunner) Search(ctx context.Context, collection *segments.Collection, selected []segments.Segment, req *querypb.SearchRequest, serverID int64) (*internalpb.SearchResults, error) {
	r.collection = collection
	r.segments = append([]segments.Segment(nil), selected...)
	r.req = req
	r.serverID = serverID
	return r.result, r.err
}

func (r *fakeSearchTaskRunner) SearchPinnedView(ctx context.Context, viewKey qviews.QueryViewKey, collection *segments.Collection, selected []segments.Segment, req *querypb.SearchRequest, serverID int64) (*internalpb.SearchResults, error) {
	r.pinnedViewKey = &viewKey
	return r.Search(ctx, collection, selected, req, serverID)
}

type fakeQueryTaskRunner struct {
	collection *segments.Collection
	segments   []segments.Segment
	req        *querypb.QueryRequest
	serverID   int64
	result     *internalpb.RetrieveResults
	err        error
}

func (r *fakeQueryTaskRunner) Query(ctx context.Context, collection *segments.Collection, selected []segments.Segment, req *querypb.QueryRequest, serverID int64) (*internalpb.RetrieveResults, error) {
	r.collection = collection
	r.segments = append([]segments.Segment(nil), selected...)
	r.req = req
	r.serverID = serverID
	return r.result, r.err
}

type fakeReadableSegment struct {
	id       int64
	vchannel string
	querySeg segments.Segment
}

func (s fakeReadableSegment) ID() int64 {
	return s.id
}

func (s fakeReadableSegment) VChannel() string {
	return s.vchannel
}

func (s fakeReadableSegment) PartitionID() int64 {
	return 0
}

func (s fakeReadableSegment) TransformStartAfterTimeTick() uint64 {
	return 0
}

func (s fakeReadableSegment) ApplyTransform(context.Context, *streamingpb.TransformLogEntry) error {
	return nil
}

func (s fakeReadableSegment) AppliedTransformTimeTick() uint64 {
	return 0
}

func (s fakeReadableSegment) WaitTransformApplied(context.Context, uint64) error {
	return nil
}

func (s fakeReadableSegment) Release(context.Context) error {
	return nil
}

func (s fakeReadableSegment) QuerySegment() segments.Segment {
	return s.querySeg
}

func (s fakeReadableSegment) Collection() *segments.Collection {
	return nil
}

type fakeTransformOnlySegment struct {
	id int64
}

func (s fakeTransformOnlySegment) ID() int64 {
	return s.id
}

func (s fakeTransformOnlySegment) VChannel() string {
	return "v1"
}

func (s fakeTransformOnlySegment) PartitionID() int64 {
	return 0
}

func (s fakeTransformOnlySegment) TransformStartAfterTimeTick() uint64 {
	return 0
}

func (s fakeTransformOnlySegment) ApplyTransform(context.Context, *streamingpb.TransformLogEntry) error {
	return nil
}

func (s fakeTransformOnlySegment) AppliedTransformTimeTick() uint64 {
	return 0
}

func (s fakeTransformOnlySegment) WaitTransformApplied(context.Context, uint64) error {
	return nil
}

func (s fakeTransformOnlySegment) Release(context.Context) error {
	return nil
}

func NewDirectSegmentTaskExecutorForTest(serverID int64, searchRunner SearchTaskRunner, queryRunner QueryTaskRunner) *DirectSegmentTaskExecutor {
	return &DirectSegmentTaskExecutor{
		serverID:     serverID,
		searchRunner: searchRunner,
		queryRunner:  queryRunner,
	}
}

type fakeSegmentWithLoadInfo struct {
	segments.Segment
	loadInfo *querypb.SegmentLoadInfo
}

func (s fakeSegmentWithLoadInfo) LoadInfo() *querypb.SegmentLoadInfo {
	return s.loadInfo
}

func TestDirectSegmentTaskExecutorChecksLocalSegmentHintBinding(t *testing.T) {
	planBytes, err := proto.Marshal(&planpb.PlanNode{
		Node: &planpb.PlanNode_VectorAnns{
			VectorAnns: &planpb.VectorANNS{
				FieldId: 101,
				QueryInfo: &planpb.QueryInfo{
					Topk:       10,
					MetricType: "L2",
				},
			},
		},
	})
	require.NoError(t, err)

	legacyReq := &internalpb.SearchRequest{
		CollectionID:       10,
		FieldId:            101,
		Nq:                 1,
		Topk:               10,
		MetricType:         "L2",
		MvccTimestamp:      99,
		SerializedExprPlan: planBytes,
	}
	mvcc := &viewpb.QueryPlanMVCC{GrowingTimetick: 101, TransformingTimetick: 99}

	validHint := &clusteringpb.VectorSegmentSearchHints{
		SnapshotVersion: 3,
		ClusterGroupId:  7,
		FieldId:         101,
		NumRows:         500,
		Queries: []*clusteringpb.VectorQueryClusterHint{
			{
				Mode:       clusteringpb.VectorQueryClusterHint_HINT_MODE_CLUSTER_LIST,
				ClusterIds: []int32{4, 1},
				TotalMccc:  200,
				BudgetK:    50,
				MinimalK:   20,
			},
		},
	}
	mismatchedGroupHint := proto.Clone(validHint).(*clusteringpb.VectorSegmentSearchHints)
	mismatchedGroupHint.ClusterGroupId = 8

	mismatchedRowsHint := proto.Clone(validHint).(*clusteringpb.VectorSegmentSearchHints)
	mismatchedRowsHint.NumRows = 499

	runner := &fakeSearchTaskRunner{result: &internalpb.SearchResults{NumQueries: 1}}
	executor := NewDirectSegmentTaskExecutorForTest(100, runner, &fakeQueryTaskRunner{})
	tasks := []qnview.QNSearchSegmentTask{
		{
			Handle: fakeSealedSegmentHandle{
				id:      1,
				segment: fakeReadableSegment{id: 1, vchannel: "v1", querySeg: fakeSegmentWithLoadInfo{loadInfo: &querypb.SegmentLoadInfo{SegmentID: 1, ClusterGroupId: 7, NumOfRows: 500}}},
			},
			Request: legacyReq,
			MVCC:    mvcc,
			Hint:    validHint,
		},
		{
			Handle: fakeSealedSegmentHandle{
				id:      2,
				segment: fakeReadableSegment{id: 2, vchannel: "v1", querySeg: fakeSegmentWithLoadInfo{loadInfo: &querypb.SegmentLoadInfo{SegmentID: 2, ClusterGroupId: 7, NumOfRows: 500}}},
			},
			Request: legacyReq,
			MVCC:    mvcc,
			Hint:    mismatchedGroupHint,
		},
		{
			Handle: fakeSealedSegmentHandle{
				id:      3,
				segment: fakeReadableSegment{id: 3, vchannel: "v1", querySeg: fakeSegmentWithLoadInfo{loadInfo: &querypb.SegmentLoadInfo{SegmentID: 3, ClusterGroupId: 7, NumOfRows: 500}}},
			},
			Request: legacyReq,
			MVCC:    mvcc,
			Hint:    mismatchedRowsHint,
		},
		{
			Handle: fakeSealedSegmentHandle{
				id:      4,
				segment: fakeReadableSegment{id: 4, vchannel: "v1", querySeg: fakeSegmentWithLoadInfo{loadInfo: &querypb.SegmentLoadInfo{SegmentID: 4, ClusterGroupId: 7, NumOfRows: 500}}},
			},
			Request:           legacyReq,
			MVCC:              mvcc,
			Hint:              validHint,
			ProbeShapeInvalid: true,
		},
	}

	_, err = executor.Search(context.Background(), tasks)
	require.NoError(t, err)
	require.NotNil(t, runner.req)
	require.Len(t, runner.req.GetVectorClusterHints(), 1, "only matching (field_id, cluster_group_id, num_rows) and valid ProbeShape should forward hints")
	assert.Same(t, validHint, runner.req.GetVectorClusterHints()[1])

	// Verify ProbeShapeValidated reuses provider validation without re-unmarshaling SerializedExprPlan,
	// and ViewKey forwards through SearchPinnedView for QueryView NQ batch merging.
	viewKey := qviews.QueryViewKey{
		ShardID: qviews.ShardID{ReplicaID: 1, VChannel: "v1"},
		QueryViewVersion: qviews.QueryViewVersion{
			DataVersion:  qviews.DataVersion{StreamingVersion: 3, CompactVersion: 1},
			QueryVersion: 2,
		},
	}
	preValidatedReq := &internalpb.SearchRequest{
		CollectionID:       10,
		FieldId:            101,
		Nq:                 1,
		Topk:               10,
		MetricType:         "L2",
		MvccTimestamp:      99,
		SerializedExprPlan: []byte("not-redecoded-when-ProbeShapeValidated-is-true"),
	}
	runner2 := &fakeSearchTaskRunner{result: &internalpb.SearchResults{NumQueries: 1}}
	executor2 := NewDirectSegmentTaskExecutorForTest(100, runner2, &fakeQueryTaskRunner{})
	_, err = executor2.Search(context.Background(), []qnview.QNSearchSegmentTask{{
		ViewKey: &viewKey,
		Handle: fakeSealedSegmentHandle{
			id:      1,
			segment: fakeReadableSegment{id: 1, vchannel: "v1", querySeg: fakeSegmentWithLoadInfo{loadInfo: &querypb.SegmentLoadInfo{SegmentID: 1, ClusterGroupId: 7, NumOfRows: 500}}},
		},
		Request:             preValidatedReq,
		MVCC:                mvcc,
		Hint:                validHint,
		ProbeShapeInvalid:   false,
		ProbeShapeValidated: true,
	}})
	require.NoError(t, err)
	require.NotNil(t, runner2.pinnedViewKey)
	assert.Equal(t, viewKey, *runner2.pinnedViewKey)
	require.Len(t, runner2.req.GetVectorClusterHints(), 1)
	assert.Same(t, validHint, runner2.req.GetVectorClusterHints()[1])
}
