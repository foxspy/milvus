package qnview

import (
	"bytes"
	"context"
	"slices"

	"github.com/milvus-io/milvus/internal/util/clusterquery"
	"github.com/milvus-io/milvus/internal/views/qviews"
	"github.com/milvus-io/milvus/internal/views/viewerror"
	"github.com/milvus-io/milvus/internal/views/viewquery"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
	"github.com/milvus-io/milvus/pkg/v3/util/stage"
)

var _ viewquery.TaskProvider = (*QNQueryViewHandler)(nil)

func (h *QNQueryViewHandler) AcquireSearchSegmentTasks(
	ctx context.Context,
	shardID qviews.ShardID,
	version qviews.QueryViewVersion,
	mvcc *viewpb.QueryPlanMVCC,
	req *internalpb.SearchRequest,
	selection *viewpb.SegmentSelection,
) (viewquery.SearchSegmentTasks, error) {
	leaseTimer := queryLease.Begin()
	lease, err := h.AcquireReadyView(ctx, shardID, version)
	leaseTimer.End(err)
	if err != nil {
		return nil, err
	}
	defer lease.Release()
	if req.GetSchemaVersion() != lease.Meta.GetSchemaVersion() {
		return nil, viewerror.NewViewInvalidated("request schema %d does not match QueryView schema %d", req.GetSchemaVersion(), lease.Meta.GetSchemaVersion())
	}

	view := qviews.FilterSelectedSegments(filterQueryNodeViewByPartitions(lease.View, req.GetPartitionIDs()), selection)
	checkProbeShape := viewquery.ClusterHintsMayBePresent(ctx)
	var (
		beforeShape         clusterquery.ProbeShape
		hadProbeShape       bool
		beforePlan          []byte
		beforeFieldID       int64
		beforeNq            int64
		beforeTopk          int64
		beforeMetric        string
		beforeIsIterator    bool
		beforeIsAdvanced    bool
		probeShapeInvalid   = true
		probeShapeValidated bool
	)
	if checkProbeShape {
		probeShapeValidated = true
		beforeShape, hadProbeShape = clusterquery.RequestProbeShape(req)
		if hadProbeShape {
			beforePlan = slices.Clone(req.GetSerializedExprPlan())
			beforeFieldID = req.GetFieldId()
			beforeNq = req.GetNq()
			beforeTopk = req.GetTopk()
			beforeMetric = req.GetMetricType()
			beforeIsIterator = req.GetIsIterator()
			beforeIsAdvanced = req.GetIsAdvanced()
		}
	}
	queryOptimizeTimer := queryOptimize.Begin()
	queryOptimizeErr := h.localOptimizer.OptimizeSearch(ctx, req)
	queryOptimizeTimer.End(queryOptimizeErr)
	if err := queryOptimizeErr; err != nil {
		return nil, err
	}
	if checkProbeShape && hadProbeShape {
		unchanged := req.GetFieldId() == beforeFieldID &&
			req.GetNq() == beforeNq &&
			req.GetTopk() == beforeTopk &&
			req.GetMetricType() == beforeMetric &&
			req.GetIsIterator() == beforeIsIterator &&
			req.GetIsAdvanced() == beforeIsAdvanced &&
			bytes.Equal(beforePlan, req.GetSerializedExprPlan())
		if unchanged {
			probeShapeInvalid = false
		} else {
			afterShape, ok := clusterquery.RequestProbeShape(req)
			probeShapeInvalid = !ok || afterShape != beforeShape
		}
	}
	key := qviews.QueryViewKey{ShardID: shardID, QueryViewVersion: version}
	queryVisibleTimer := queryVisible.Begin()
	queryVisibleErr := h.segMgr.WaitTransformVisible(ctx, key, mvcc.GetTransformingTimetick())
	queryVisibleTimer.End(queryVisibleErr)
	if err := queryVisibleErr; err != nil {
		return nil, err
	}
	handlesTimer := queryHandles.Begin()
	handles, err := h.segMgr.AcquireSealedSegmentHandles(ctx, key, view, mvcc.GetTransformingTimetick())
	handlesTimer.End(err)
	if err != nil {
		return nil, err
	}
	viewKey := key
	tasks := make([]QNSearchSegmentTask, 0, len(handles))
	for _, handle := range handles {
		tasks = append(tasks, QNSearchSegmentTask{
			ViewKey:             &viewKey,
			Handle:              handle,
			Request:             req,
			MVCC:                mvcc,
			ProbeShapeInvalid:   probeShapeInvalid,
			ProbeShapeValidated: probeShapeValidated,
		})
	}
	return NewQNSearchSegmentTasks(tasks), nil
}

func (h *QNQueryViewHandler) AcquireQuerySegmentTasks(
	ctx context.Context,
	shardID qviews.ShardID,
	version qviews.QueryViewVersion,
	mvcc *viewpb.QueryPlanMVCC,
	req *internalpb.RetrieveRequest,
	selection *viewpb.SegmentSelection,
) (viewquery.QuerySegmentTasks, error) {
	leaseTimer := queryLease.Begin()
	lease, err := h.AcquireReadyView(ctx, shardID, version)
	leaseTimer.End(err)
	if err != nil {
		return nil, err
	}
	defer lease.Release()
	if req.GetSchemaVersion() != lease.Meta.GetSchemaVersion() {
		return nil, viewerror.NewViewInvalidated("request schema %d does not match QueryView schema %d", req.GetSchemaVersion(), lease.Meta.GetSchemaVersion())
	}

	view := qviews.FilterSelectedSegments(filterQueryNodeViewByPartitions(lease.View, req.GetPartitionIDs()), selection)
	queryOptimizeTimer := queryOptimize.Begin()
	queryOptimizeErr := h.localOptimizer.OptimizeRetrieve(ctx, req)
	queryOptimizeTimer.End(queryOptimizeErr)
	if err := queryOptimizeErr; err != nil {
		return nil, err
	}
	key := qviews.QueryViewKey{ShardID: shardID, QueryViewVersion: version}
	queryVisibleTimer := queryVisible.Begin()
	queryVisibleErr := h.segMgr.WaitTransformVisible(ctx, key, mvcc.GetTransformingTimetick())
	queryVisibleTimer.End(queryVisibleErr)
	if err := queryVisibleErr; err != nil {
		return nil, err
	}
	handlesTimer := queryHandles.Begin()
	handles, err := h.segMgr.AcquireSealedSegmentHandles(ctx, key, view, mvcc.GetTransformingTimetick())
	handlesTimer.End(err)
	if err != nil {
		return nil, err
	}
	tasks := make([]QNQuerySegmentTask, 0, len(handles))
	for _, handle := range handles {
		tasks = append(tasks, QNQuerySegmentTask{
			Handle:  handle,
			Request: req,
			MVCC:    mvcc,
		})
	}
	return NewQNQuerySegmentTasks(tasks), nil
}

var (
	queryLease    = stage.New("queryNode", "query_acquire", "lease")
	queryOptimize = stage.New("queryNode", "query_acquire", "local_optimize")
	queryVisible  = stage.New("queryNode", "query_acquire", "visibility_wait")
	queryHandles  = stage.New("queryNode", "query_acquire", "segment_handles")
)
