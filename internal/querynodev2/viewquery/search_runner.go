package viewquery

import (
	"context"

	"github.com/milvus-io/milvus/internal/querynodev2/segments"
	"github.com/milvus-io/milvus/internal/querynodev2/tasks"
	"github.com/milvus-io/milvus/internal/views/qviews"
	"github.com/milvus-io/milvus/pkg/v3/proto/internalpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/querypb"
	"github.com/milvus-io/milvus/pkg/v3/util/paramtable"
)

type SearchTaskRunner interface {
	Search(ctx context.Context, collection *segments.Collection, selected []segments.Segment, req *querypb.SearchRequest, serverID int64) (*internalpb.SearchResults, error)
}

type pinnedViewSearchTaskRunner interface {
	SearchPinnedView(ctx context.Context, viewKey qviews.QueryViewKey, collection *segments.Collection, selected []segments.Segment, req *querypb.SearchRequest, serverID int64) (*internalpb.SearchResults, error)
}

type searchTaskRunner struct{ schedule ScheduleRead }

func (r searchTaskRunner) Search(ctx context.Context, collection *segments.Collection, selected []segments.Segment, req *querypb.SearchRequest, serverID int64) (*internalpb.SearchResults, error) {
	return r.runTask(tasks.NewSearchTaskOnSegments(ctx, collection, selected, req, serverID))
}

func (r searchTaskRunner) SearchPinnedView(ctx context.Context, viewKey qviews.QueryViewKey, collection *segments.Collection, selected []segments.Segment, req *querypb.SearchRequest, serverID int64) (*internalpb.SearchResults, error) {
	return r.runTask(tasks.NewSearchTaskOnPinnedView(ctx, viewKey, collection, selected, req, serverID))
}

func (r searchTaskRunner) runTask(task *tasks.SearchTask) (*internalpb.SearchResults, error) {
	var err error
	if r.schedule != nil && paramtable.Get().QueryNodeCfg.MaxQueueWaitRatio.GetAsFloat() > 0 {
		err = r.schedule(task)
	} else {
		err = task.Execute()
	}
	if err != nil {
		return nil, err
	}
	return task.SearchResult(), nil
}
