package viewquery

import (
	"context"

	"github.com/milvus-io/milvus/pkg/v3/proto/clusteringpb"
	"github.com/milvus-io/milvus/pkg/v3/proto/viewpb"
)

// SearchSegmentTask is a node-local search task over a concrete segment.
type SearchSegmentTask interface{}

// QuerySegmentTask is a node-local query task over a concrete segment.
type QuerySegmentTask interface{}

// SearchSegmentTasks owns the search lifecycle refs for all selected segments.
type SearchSegmentTasks interface {
	Tasks() []SearchSegmentTask
	Release()
}

// QuerySegmentTasks owns the query lifecycle refs for all selected segments.
type QuerySegmentTasks interface {
	Tasks() []QuerySegmentTask
	Release()
}

// SearchTasksWithOptions adds request-local execution controls without changing
// the provider's ownership of the selected physical resources.
type SearchTasksWithOptions struct {
	SearchSegmentTasks
	VectorClusterHints map[int64]*clusteringpb.VectorSegmentSearchHints
	Options            *viewpb.SearchExecutionOptions
}

func SearchOptions(tasks SearchSegmentTasks) *viewpb.SearchExecutionOptions {
	if configured, ok := tasks.(*SearchTasksWithOptions); ok {
		return configured.Options
	}
	return nil
}

type clusterHintsPresentKey struct{}

// WithClusterHintsPresent records on ctx whether the enclosing SearchOnViewRequest carries
// active VectorClusterHints so TaskProvider implementations can bypass plan decoding on ordinary searches.
func WithClusterHintsPresent(ctx context.Context, hasHints bool) context.Context {
	return context.WithValue(ctx, clusterHintsPresentKey{}, hasHints)
}

// ClusterHintsMayBePresent returns false only when an enclosing SearchOnView server explicitly marked
// hasHints == false; direct TaskProvider callers without server context default to true.
func ClusterHintsMayBePresent(ctx context.Context) bool {
	if ctx != nil {
		if v, ok := ctx.Value(clusterHintsPresentKey{}).(bool); ok {
			return v
		}
	}
	return true
}
