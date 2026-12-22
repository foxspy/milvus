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

package planparserv2

import (
	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

func isPackableInt64Column(col *planpb.ColumnInfo) bool {
	if col == nil || col.GetIsElementLevel() || len(col.GetNestedPath()) != 0 {
		return false
	}
	switch col.GetDataType() {
	case schemapb.DataType_Int8,
		schemapb.DataType_Int16,
		schemapb.DataType_Int32,
		schemapb.DataType_Int64,
		schemapb.DataType_Timestamptz:
		return true
	default:
		return false
	}
}

func cloneAndPackTermExpr(te *planpb.TermExpr) (*planpb.TermExpr, bool) {
	if te == nil || te.GetIsInField() || len(te.GetInt64Values()) > 0 {
		return te, false
	}
	vals := te.GetValues()
	if len(vals) == 0 || !isPackableInt64Column(te.GetColumnInfo()) {
		return te, false
	}
	for _, v := range vals {
		if v == nil {
			return te, false
		}
		if _, ok := v.GetVal().(*planpb.GenericValue_Int64Val); !ok {
			return te, false
		}
	}
	packed := make([]int64, len(vals))
	for i, v := range vals {
		packed[i] = v.GetInt64Val()
	}
	return &planpb.TermExpr{
		ColumnInfo:           te.GetColumnInfo(),
		IsInField:            te.GetIsInField(),
		TemplateVariableName: te.GetTemplateVariableName(),
		Int64Values:          packed,
	}, true
}

func cloneAndPackExprTree(expr *planpb.Expr) (*planpb.Expr, bool) {
	if expr == nil {
		return nil, false
	}
	switch inner := expr.GetExpr().(type) {
	case *planpb.Expr_TermExpr:
		packedTerm, changed := cloneAndPackTermExpr(inner.TermExpr)
		if !changed {
			return expr, false
		}
		return &planpb.Expr{
			Expr:       &planpb.Expr_TermExpr{TermExpr: packedTerm},
			IsTemplate: expr.GetIsTemplate(),
		}, true
	case *planpb.Expr_UnaryExpr:
		if inner.UnaryExpr == nil {
			return expr, false
		}
		child, changed := cloneAndPackExprTree(inner.UnaryExpr.GetChild())
		if !changed {
			return expr, false
		}
		return &planpb.Expr{
			Expr: &planpb.Expr_UnaryExpr{
				UnaryExpr: &planpb.UnaryExpr{
					Op:    inner.UnaryExpr.GetOp(),
					Child: child,
				},
			},
			IsTemplate: expr.GetIsTemplate(),
		}, true
	case *planpb.Expr_BinaryExpr:
		if inner.BinaryExpr == nil {
			return expr, false
		}
		left, lChanged := cloneAndPackExprTree(inner.BinaryExpr.GetLeft())
		right, rChanged := cloneAndPackExprTree(inner.BinaryExpr.GetRight())
		if !lChanged && !rChanged {
			return expr, false
		}
		return &planpb.Expr{
			Expr: &planpb.Expr_BinaryExpr{
				BinaryExpr: &planpb.BinaryExpr{
					Op:    inner.BinaryExpr.GetOp(),
					Left:  left,
					Right: right,
				},
			},
			IsTemplate: expr.GetIsTemplate(),
		}, true
	case *planpb.Expr_RandomSampleExpr:
		if inner.RandomSampleExpr == nil {
			return expr, false
		}
		pred, changed := cloneAndPackExprTree(inner.RandomSampleExpr.GetPredicate())
		if !changed {
			return expr, false
		}
		return &planpb.Expr{
			Expr: &planpb.Expr_RandomSampleExpr{
				RandomSampleExpr: &planpb.RandomSampleExpr{
					SampleFactor: inner.RandomSampleExpr.GetSampleFactor(),
					Predicate:    pred,
				},
			},
			IsTemplate: expr.GetIsTemplate(),
		}, true
	case *planpb.Expr_ElementFilterExpr:
		if inner.ElementFilterExpr == nil {
			return expr, false
		}
		elemExpr, eChanged := cloneAndPackExprTree(inner.ElementFilterExpr.GetElementExpr())
		predExpr, pChanged := cloneAndPackExprTree(inner.ElementFilterExpr.GetPredicate())
		if !eChanged && !pChanged {
			return expr, false
		}
		return &planpb.Expr{
			Expr: &planpb.Expr_ElementFilterExpr{
				ElementFilterExpr: &planpb.ElementFilterExpr{
					ElementExpr: elemExpr,
					StructName:  inner.ElementFilterExpr.GetStructName(),
					Predicate:   predExpr,
				},
			},
			IsTemplate: expr.GetIsTemplate(),
		}, true
	default:
		return expr, false
	}
}

// CloneAndPackTermExprsForWire returns a copy-on-write clone of plan where
// homogeneous scalar integer TermExpr value lists are packed into Int64Values
// to avoid per-element GenericValue submessage serialization overhead.
// The input plan is never mutated.
func CloneAndPackTermExprsForWire(plan *planpb.PlanNode) *planpb.PlanNode {
	if plan == nil {
		return nil
	}
	changed := false
	cloned := *plan

	switch node := plan.GetNode().(type) {
	case *planpb.PlanNode_VectorAnns:
		if node.VectorAnns != nil {
			if pred, ok := cloneAndPackExprTree(node.VectorAnns.GetPredicates()); ok {
				va := *node.VectorAnns
				va.Predicates = pred
				cloned.Node = &planpb.PlanNode_VectorAnns{VectorAnns: &va}
				changed = true
			}
		}
	case *planpb.PlanNode_Query:
		if node.Query != nil {
			if pred, ok := cloneAndPackExprTree(node.Query.GetPredicates()); ok {
				q := *node.Query
				q.Predicates = pred
				cloned.Node = &planpb.PlanNode_Query{Query: &q}
				changed = true
			}
		}
	case *planpb.PlanNode_Predicates:
		if pred, ok := cloneAndPackExprTree(node.Predicates); ok {
			cloned.Node = &planpb.PlanNode_Predicates{Predicates: pred}
			changed = true
		}
	}

	if scorers := plan.GetScorers(); len(scorers) > 0 {
		var clonedScorers []*planpb.ScoreFunction
		for i, sc := range scorers {
			if sc == nil {
				continue
			}
			if pred, ok := cloneAndPackExprTree(sc.GetFilter()); ok {
				if clonedScorers == nil {
					clonedScorers = make([]*planpb.ScoreFunction, len(scorers))
					copy(clonedScorers, scorers)
				}
				scCopy := *sc
				scCopy.Filter = pred
				clonedScorers[i] = &scCopy
				changed = true
			}
		}
		if clonedScorers != nil {
			cloned.Scorers = clonedScorers
		}
	}

	if !changed {
		return plan
	}
	return &cloned
}
