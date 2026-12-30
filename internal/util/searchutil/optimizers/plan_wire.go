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

package optimizers

import (
	"google.golang.org/protobuf/encoding/protowire"
	"google.golang.org/protobuf/proto"

	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

const (
	wirePlanNodeVectorAnns = 1
	wirePlanNodePredicates = 2
	wirePlanNodeQuery      = 4

	wireVectorAnnsVectorType = 1
	wireVectorAnnsFieldID    = 2
	wireVectorAnnsPredicates = 3
	wireVectorAnnsQueryInfo  = 4

	wireExprElementFilter = 19
	wireExprMaxOneof      = 21
)

type scannedVectorAnnsPlan struct {
	vectorType       planpb.VectorType
	fieldID          int64
	hasPredicates    bool
	hasElementFilter bool
	queryInfo        *planpb.QueryInfo
}

// ScanVectorAnnsSupportsFilterOnly checks whether serializedPlan is a valid
// VectorANNS PlanNode whose root predicate is not an ElementFilterExpr, without
// decoding the full expression tree (such as large IN / TermExpr arrays).
func ScanVectorAnnsSupportsFilterOnly(serializedPlan []byte) (bool, bool) {
	scanned, ok := scanVectorAnnsPlan(serializedPlan, false)
	if !ok {
		return false, false
	}
	return !scanned.hasElementFilter, true
}

// scanVectorAnnsPlan parses VectorANNS metadata and QueryInfo from a serialized
// PlanNode while skipping VectorANNS.predicates decoding. Returns (_, false) on
// non-VectorANNS nodes or any wire framing error so callers can fall back to
// full proto.Unmarshal.
func scanVectorAnnsPlan(serializedPlan []byte, decodeQueryInfo bool) (scannedVectorAnnsPlan, bool) {
	var annsBytes []byte
	hasVectorAnns := false
	for b := serializedPlan; len(b) > 0; {
		num, typ, n := protowire.ConsumeTag(b)
		if n < 0 || num > protowire.MaxValidNumber {
			return scannedVectorAnnsPlan{}, false
		}
		b = b[n:]
		switch num {
		case wirePlanNodeVectorAnns:
			if typ != protowire.BytesType {
				return scannedVectorAnnsPlan{}, false
			}
			val, m := protowire.ConsumeBytes(b)
			if m < 0 {
				return scannedVectorAnnsPlan{}, false
			}
			// Multiple occurrences of the same message field merge in protobuf;
			// fall back to full proto.Unmarshal in that rare case.
			if hasVectorAnns {
				return scannedVectorAnnsPlan{}, false
			}
			annsBytes = val
			hasVectorAnns = true
			b = b[m:]
		case wirePlanNodePredicates, wirePlanNodeQuery:
			// Another PlanNode.Node oneof member overrides vector_anns.
			return scannedVectorAnnsPlan{}, false
		default:
			m := protowire.ConsumeFieldValue(num, typ, b)
			if m < 0 {
				return scannedVectorAnnsPlan{}, false
			}
			b = b[m:]
		}
	}
	if !hasVectorAnns {
		return scannedVectorAnnsPlan{}, false
	}

	var out scannedVectorAnnsPlan
	var predBytes []byte
	for b := annsBytes; len(b) > 0; {
		num, typ, n := protowire.ConsumeTag(b)
		if n < 0 || num > protowire.MaxValidNumber {
			return scannedVectorAnnsPlan{}, false
		}
		b = b[n:]
		switch num {
		case wireVectorAnnsVectorType:
			if typ != protowire.VarintType {
				return scannedVectorAnnsPlan{}, false
			}
			v, m := protowire.ConsumeVarint(b)
			if m < 0 {
				return scannedVectorAnnsPlan{}, false
			}
			out.vectorType = planpb.VectorType(v)
			b = b[m:]
		case wireVectorAnnsFieldID:
			if typ != protowire.VarintType {
				return scannedVectorAnnsPlan{}, false
			}
			v, m := protowire.ConsumeVarint(b)
			if m < 0 {
				return scannedVectorAnnsPlan{}, false
			}
			out.fieldID = int64(v)
			b = b[m:]
		case wireVectorAnnsPredicates:
			if typ != protowire.BytesType {
				return scannedVectorAnnsPlan{}, false
			}
			val, m := protowire.ConsumeBytes(b)
			if m < 0 {
				return scannedVectorAnnsPlan{}, false
			}
			if out.hasPredicates {
				return scannedVectorAnnsPlan{}, false
			}
			out.hasPredicates = true
			predBytes = val
			b = b[m:]
		case wireVectorAnnsQueryInfo:
			if typ != protowire.BytesType {
				return scannedVectorAnnsPlan{}, false
			}
			val, m := protowire.ConsumeBytes(b)
			if m < 0 {
				return scannedVectorAnnsPlan{}, false
			}
			if decodeQueryInfo {
				if out.queryInfo == nil {
					out.queryInfo = &planpb.QueryInfo{}
				}
				if err := (proto.UnmarshalOptions{Merge: true}).Unmarshal(val, out.queryInfo); err != nil {
					return scannedVectorAnnsPlan{}, false
				}
			}
			b = b[m:]
		default:
			m := protowire.ConsumeFieldValue(num, typ, b)
			if m < 0 {
				return scannedVectorAnnsPlan{}, false
			}
			b = b[m:]
		}
	}

	if out.hasPredicates {
		var activeExprTag protowire.Number
		for b := predBytes; len(b) > 0; {
			num, typ, n := protowire.ConsumeTag(b)
			if n < 0 || num > protowire.MaxValidNumber {
				return scannedVectorAnnsPlan{}, false
			}
			b = b[n:]
			m := protowire.ConsumeFieldValue(num, typ, b)
			if m < 0 {
				return scannedVectorAnnsPlan{}, false
			}
			if num >= 1 && num <= wireExprMaxOneof {
				activeExprTag = num
			}
			b = b[m:]
		}
		out.hasElementFilter = activeExprTag == wireExprElementFilter
	}
	return out, true
}

// spliceVectorAnnsQueryInfo replaces VectorANNS.query_info inside serializedPlan
// without decoding or re-encoding VectorANNS.predicates.
func spliceVectorAnnsQueryInfo(serializedPlan []byte, queryInfo *planpb.QueryInfo) ([]byte, error) {
	qiBytes, err := proto.Marshal(queryInfo)
	if err != nil {
		return nil, err
	}
	out := make([]byte, 0, len(serializedPlan)+len(qiBytes)+16)
	for b := serializedPlan; len(b) > 0; {
		num, typ, n := protowire.ConsumeTag(b)
		if n < 0 {
			return nil, protowire.ParseError(n)
		}
		if num == wirePlanNodeVectorAnns && typ == protowire.BytesType {
			annsBytes, m := protowire.ConsumeBytes(b[n:])
			if m < 0 {
				return nil, protowire.ParseError(m)
			}
			newAnns := make([]byte, 0, len(annsBytes)+len(qiBytes)+8)
			for ab := annsBytes; len(ab) > 0; {
				anum, atyp, an := protowire.ConsumeTag(ab)
				if an < 0 {
					return nil, protowire.ParseError(an)
				}
				am := protowire.ConsumeFieldValue(anum, atyp, ab[an:])
				if am < 0 {
					return nil, protowire.ParseError(am)
				}
				if anum != wireVectorAnnsQueryInfo {
					newAnns = append(newAnns, ab[:an+am]...)
				}
				ab = ab[an+am:]
			}
			newAnns = protowire.AppendTag(newAnns, wireVectorAnnsQueryInfo, protowire.BytesType)
			newAnns = protowire.AppendBytes(newAnns, qiBytes)

			out = protowire.AppendTag(out, wirePlanNodeVectorAnns, protowire.BytesType)
			out = protowire.AppendBytes(out, newAnns)
			b = b[n+m:]
			continue
		}
		m := protowire.ConsumeFieldValue(num, typ, b[n:])
		if m < 0 {
			return nil, protowire.ParseError(m)
		}
		out = append(out, b[:n+m]...)
		b = b[n+m:]
	}
	return out, nil
}
