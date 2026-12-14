package viewquery

import (
	"context"

	"github.com/milvus-io/milvus/internal/querynodev2/qnview"
	"github.com/milvus-io/milvus/internal/util/clusterquery"
	"github.com/milvus-io/milvus/internal/util/searchutil/scheduler"
	"github.com/milvus-io/milvus/internal/views/qviews"
	"github.com/milvus-io/milvus/pkg/v3/metrics"
	"github.com/milvus-io/milvus/pkg/v3/proto/clusteringpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
)

var _ SegmentTaskExecutor = (*DirectSegmentTaskExecutor)(nil)

type DirectSegmentTaskExecutor struct {
	serverID     int64
	searchRunner SearchTaskRunner
	queryRunner  QueryTaskRunner
}

// ScheduleRead submits to the QueryNode read queue and waits for completion.
// The caller owns the selected segment handles throughout this call.
type ScheduleRead func(scheduler.Task) error

func NewDirectSegmentTaskExecutor(serverID int64, schedule ScheduleRead) *DirectSegmentTaskExecutor {
	return &DirectSegmentTaskExecutor{
		serverID:     serverID,
		searchRunner: searchTaskRunner{schedule: schedule},
		queryRunner:  queryTaskRunner{schedule: schedule},
	}
}

func (e *DirectSegmentTaskExecutor) Search(ctx context.Context, tasks []qnview.QNSearchSegmentTask) (*internalpb.SearchResults, error) {
	collection, selected, handles, err := searchExecutionScope(tasks)
	if err != nil {
		return nil, err
	}
	req := buildQNSearchRequest(tasks[0].Request, handles)
	req.FilterOnly = tasks[0].Options.GetFilterOnly()
	req.EnableExprCache = tasks[0].Options.GetEnableExprCache()
	hasAnyHint := false
	if !req.FilterOnly {
		for _, task := range tasks {
			if task.Hint != nil {
				hasAnyHint = true
				break
			}
		}
	}
	if hasAnyHint {
		var (
			checkedFallbackSupport bool
			fallbackSupported      bool
		)
		nq := req.GetReq().GetNq()
		fieldID := req.GetReq().GetFieldId()
		for i, task := range tasks {
			h := task.Hint
			if h == nil {
				continue
			}
			var requestSupported bool
			if task.ProbeShapeInvalid {
				requestSupported = false
			} else if task.ProbeShapeValidated {
				requestSupported = true
			} else {
				if !checkedFallbackSupport {
					fallbackSupported = clusterquery.SupportsRequest(req.GetReq())
					checkedFallbackSupport = true
				}
				requestSupported = fallbackSupported
			}
			valid := requestSupported && task.Handle != nil && i < len(selected)
			if valid {
				seg := selected[i]
				valid = seg != nil && seg.LoadInfo() != nil
				if valid {
					info := seg.LoadInfo()
					_, countOK := clusterquery.Count(h, nq)
					valid = countOK &&
						info.GetClusterGroupId() > 0 &&
						h.GetClusterGroupId() == info.GetClusterGroupId() &&
						h.GetFieldId() == fieldID &&
						h.GetNumRows() == info.GetNumOfRows()
				}
			}
			if !valid {
				metrics.ClusterQueryHintSegmentsTotal.WithLabelValues("unconstrained_fallback").Inc()
				continue
			}
			if req.VectorClusterHints == nil {
				req.VectorClusterHints = make(map[int64]*clusteringpb.VectorSegmentSearchHints, len(tasks))
			}
			req.VectorClusterHints[task.Handle.ID()] = h
			metrics.ClusterQueryHintSegmentsTotal.WithLabelValues(classifySegmentHintMode(h, nq)).Inc()
		}
	}
	if viewKey, ok := sharedPinnedViewKey(tasks); ok {
		if pinnedRunner, ok := e.searchRunner.(pinnedViewSearchTaskRunner); ok {
			return pinnedRunner.SearchPinnedView(ctx, viewKey, collection, selected, req, e.serverID)
		}
	}
	return e.searchRunner.Search(ctx, collection, selected, req, e.serverID)
}

func sharedPinnedViewKey(tasks []qnview.QNSearchSegmentTask) (qviews.QueryViewKey, bool) {
	if len(tasks) == 0 || tasks[0].ViewKey == nil {
		return qviews.QueryViewKey{}, false
	}
	first := *tasks[0].ViewKey
	for _, t := range tasks[1:] {
		if t.ViewKey == nil || *t.ViewKey != first {
			return qviews.QueryViewKey{}, false
		}
	}
	return first, true
}

func classifySegmentHintMode(h *clusteringpb.VectorSegmentSearchHints, nq int64) string {
	if clusterquery.Empty(h, nq) {
		return "pruned_empty"
	}
	for _, q := range h.GetQueries() {
		if q.GetMode() == clusteringpb.VectorQueryClusterHint_HINT_MODE_CLUSTER_LIST {
			return "cluster_list"
		}
	}
	return "unconstrained_fallback"
}

func (e *DirectSegmentTaskExecutor) Query(ctx context.Context, tasks []qnview.QNQuerySegmentTask) (*internalpb.RetrieveResults, error) {
	collection, selected, handles, err := queryExecutionScope(tasks)
	if err != nil {
		return nil, err
	}
	req := buildQNQueryRequest(tasks[0].Request, tasks[0].MVCC, handles)
	return e.queryRunner.Query(ctx, collection, selected, req, e.serverID)
}
