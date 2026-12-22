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
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

func TestCloneAndPackTermExprsForWire(t *testing.T) {
	makeIntVal := func(v int64) *planpb.GenericValue {
		return &planpb.GenericValue{Val: &planpb.GenericValue_Int64Val{Int64Val: v}}
	}
	makeStrVal := func(s string) *planpb.GenericValue {
		return &planpb.GenericValue{Val: &planpb.GenericValue_StringVal{StringVal: s}}
	}

	t.Run("packs scalar integer TermExpr without mutating input", func(t *testing.T) {
		origTerm := &planpb.TermExpr{
			ColumnInfo: &planpb.ColumnInfo{
				FieldId:  101,
				DataType: schemapb.DataType_Int64,
			},
			Values:               []*planpb.GenericValue{makeIntVal(30), makeIntVal(10), makeIntVal(20)},
			TemplateVariableName: "ids",
		}
		origPlan := &planpb.PlanNode{
			Node: &planpb.PlanNode_VectorAnns{
				VectorAnns: &planpb.VectorANNS{
					Predicates: &planpb.Expr{
						Expr:       &planpb.Expr_TermExpr{TermExpr: origTerm},
						IsTemplate: true,
					},
				},
			},
		}

		packedPlan := CloneAndPackTermExprsForWire(origPlan)
		require.NotSame(t, origPlan, packedPlan)

		// Original plan remains untouched.
		require.Len(t, origTerm.GetValues(), 3)
		require.Empty(t, origTerm.GetInt64Values())

		packedTerm := packedPlan.GetVectorAnns().GetPredicates().GetTermExpr()
		require.NotNil(t, packedTerm)
		assert.Empty(t, packedTerm.GetValues())
		assert.Equal(t, []int64{30, 10, 20}, packedTerm.GetInt64Values())

		// Log redaction still elides template values on packed plan and restores cleanly.
		logStr := RedactPlanForLog(packedPlan).String()
		assert.Contains(t, logStr, "<template ids elided, 3 values>")
		assert.NotContains(t, logStr, "30")
		assert.Empty(t, packedTerm.GetValues())
		assert.Equal(t, []int64{30, 10, 20}, packedTerm.GetInt64Values())
	})

	t.Run("skips non-integer, nested JSON, element-level, and is_in_field TermExpr", func(t *testing.T) {
		strTerm := &planpb.Expr{
			Expr: &planpb.Expr_TermExpr{
				TermExpr: &planpb.TermExpr{
					ColumnInfo: &planpb.ColumnInfo{FieldId: 102, DataType: schemapb.DataType_VarChar},
					Values:     []*planpb.GenericValue{makeStrVal("a"), makeStrVal("b")},
				},
			},
		}
		jsonTerm := &planpb.Expr{
			Expr: &planpb.Expr_TermExpr{
				TermExpr: &planpb.TermExpr{
					ColumnInfo: &planpb.ColumnInfo{FieldId: 103, DataType: schemapb.DataType_JSON, NestedPath: []string{"k"}},
					Values:     []*planpb.GenericValue{makeIntVal(1)},
				},
			},
		}
		plan := &planpb.PlanNode{
			Node: &planpb.PlanNode_Query{
				Query: &planpb.QueryPlanNode{
					Predicates: &planpb.Expr{
						Expr: &planpb.Expr_BinaryExpr{
							BinaryExpr: &planpb.BinaryExpr{
								Op:    planpb.BinaryExpr_LogicalAnd,
								Left:  strTerm,
								Right: jsonTerm,
							},
						},
					},
				},
			},
		}
		out := CloneAndPackTermExprsForWire(plan)
		assert.Same(t, plan, out)
	})
}
