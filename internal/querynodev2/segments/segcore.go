package segments

import "github.com/milvus-io/milvus/internal/util/segcore"

type (
	SearchRequest = segcore.SearchRequest
	SearchResult  = segcore.SearchResult
	SearchPlan    = segcore.SearchPlan
	RetrievePlan  = segcore.RetrievePlan
)

func DeleteSearchResults(results []*SearchResult) {
	segcore.ReleaseSearchResults(results)
}
