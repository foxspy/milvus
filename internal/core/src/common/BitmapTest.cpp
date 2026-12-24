// Copyright (C) 2019-2020 Zilliz. All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License"); you may not use this file except in compliance
// with the License. You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software distributed under the License
// is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express
// or implied. See the License for the specific language governing permissions and limitations under the License

#include <folly/FBVector.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <unordered_set>
#include <vector>

#include "bitset/bitset.h"
#include "bitset/common.h"
#include "bitset/detail/element_vectorized.h"
#include "common/Schema.h"
#include "common/Types.h"
#include "gtest/gtest.h"
#include "index/ScalarIndexSort.h"
#include "segcore/Collection.h"
#include "test_utils/DataGen.h"

TEST(Bitmap, Naive) {
    using namespace milvus;
    using namespace milvus::segcore;

    auto schema = std::make_shared<Schema>();
    auto field_id = schema->AddDebugField("height", DataType::FLOAT);
    int N = 10000;
    auto raw_data = DataGen(schema, N);
    auto vec = raw_data.get_col<float>(field_id);
    auto sort_index = std::make_shared<index::ScalarIndexSort<float>>();
    sort_index->Build(N, vec.data());
    {
        auto res = sort_index->Range(0, OpType::LessThan);
        double count = 0;
        for (size_t i = 0; i < res.size(); ++i) {
            if (res[i] == true)
                count++;
        }
        ASSERT_NEAR(count / N, 0.5, 0.01);
    }
    {
        auto res = sort_index->Range(-1, false, 1, true);
        double count = 0;
        for (size_t i = 0; i < res.size(); ++i) {
            if (res[i] == true)
                count++;
        }
        ASSERT_NEAR(count / N, 0.682, 0.01);
    }
}

TEST(Bitmap, ScalarIndexSortBatchInAndNotIn) {
    using namespace milvus;
    constexpr size_t N = 50000;
    std::mt19937_64 rng(42);
    std::uniform_int_distribution<int64_t> dist(100, 20000);

    std::vector<int64_t> col(N);
    auto valid = std::make_unique<bool[]>(N);
    for (size_t i = 0; i < N; ++i) {
        col[i] = dist(rng);
        valid[i] = (i % 17 != 0);
    }

    auto idx = index::CreateScalarIndexSort<int64_t>();
    idx->Build(N, col.data(), valid.get());

    // Query includes out-of-range (<100, >20000), unsorted, and duplicate keys.
    std::vector<int64_t> query_vals;
    query_vals.push_back(-500);
    query_vals.push_back(99);
    query_vals.push_back(20001);
    query_vals.push_back(999999);
    for (int i = 0; i < 400; ++i) {
        int64_t v = static_cast<int64_t>(50 + i * 53);
        query_vals.push_back(v);
        if (i % 5 == 0) {
            query_vals.push_back(v);  // duplicate
        }
    }
    std::shuffle(query_vals.begin(), query_vals.end(), rng);

    std::unordered_set<int64_t> gt_set(query_vals.begin(), query_vals.end());
    auto in_bits = idx->In(query_vals.size(), query_vals.data());
    auto not_in_bits = idx->NotIn(query_vals.size(), query_vals.data());

    std::sort(query_vals.begin(), query_vals.end());
    query_vals.erase(std::unique(query_vals.begin(), query_vals.end()),
                     query_vals.end());
    auto sorted_in_bits = idx->In(query_vals.size(), query_vals.data());

    ASSERT_EQ(in_bits.size(), N);
    ASSERT_EQ(not_in_bits.size(), N);
    ASSERT_EQ(sorted_in_bits.size(), N);
    for (size_t i = 0; i < N; ++i) {
        const bool expected_in = valid[i] && (gt_set.count(col[i]) > 0);
        const bool expected_not_in = valid[i] && (gt_set.count(col[i]) == 0);
        ASSERT_EQ(in_bits[i], expected_in) << "row " << i;
        ASSERT_EQ(sorted_in_bits[i], expected_in) << "row " << i;
        ASSERT_EQ(not_in_bits[i], expected_not_in) << "row " << i;
    }

    // Out-of-bounds fast exit and empty list
    const int64_t oob[2] = {-10, 500000};
    auto empty_oob = idx->In(2, oob);
    EXPECT_TRUE(empty_oob.none());
    auto empty_zero = idx->In(0, oob);
    EXPECT_TRUE(empty_zero.none());

    // Bool index edge cases
    bool bool_col[6] = {true, false, true, false, false, true};
    auto bool_idx = index::CreateScalarIndexSort<bool>();
    bool_idx->Build(6, bool_col);
    const bool q_true[1] = {true};
    const bool q_false[1] = {false};
    const bool q_both[3] = {false, true, false};
    auto b_true = bool_idx->In(1, q_true);
    auto b_false = bool_idx->In(1, q_false);
    auto b_both = bool_idx->In(3, q_both);
    EXPECT_EQ(b_true.count(), 3);
    EXPECT_EQ(b_false.count(), 3);
    EXPECT_EQ(b_both.count(), 6);

    // Float index with NaN and -0.0 in query
    float float_col[4] = {-2.5f, 0.0f, 3.5f, 7.0f};
    auto float_idx = index::CreateScalarIndexSort<float>();
    float_idx->Build(4, float_col);
    const float q_float[3] = {
        std::numeric_limits<float>::quiet_NaN(), -0.0f, 7.0f};
    auto f_res = float_idx->In(3, q_float);
    EXPECT_FALSE(f_res[0]);
    EXPECT_TRUE(f_res[1]);
    EXPECT_FALSE(f_res[2]);
    EXPECT_TRUE(f_res[3]);
}

TEST(Bitmap, AdaptiveSparseRadixNormalize) {
    using namespace milvus;
    constexpr size_t kUniverse = 2000000;
    constexpr size_t kCap = 20000;
    auto sparse_bm = TargetBitmap::Adaptive(kUniverse, true, kCap, 1);

    std::mt19937 rng(12345);
    std::uniform_int_distribution<int32_t> dist(0, kUniverse - 1);
    std::vector<int32_t> expected;
    expected.reserve(5000);
    for (int i = 0; i < 4000; ++i) {
        int32_t id = dist(rng);
        sparse_bm[id] = false;  // surviving candidate (unset bit)
        expected.push_back(id);
        if (i % 7 == 0) {
            sparse_bm[id] = false;  // duplicate insertion
            expected.push_back(id);
        }
    }
    std::sort(expected.begin(), expected.end());
    expected.erase(std::unique(expected.begin(), expected.end()),
                   expected.end());

    ASSERT_TRUE(sparse_bm.is_sparse());
    ASSERT_TRUE(sparse_bm.is_enumerable_filtered());

    std::vector<int32_t> actual;
    size_t cursor = 0;
    int32_t batch[512];
    for (;;) {
        size_t n = sparse_bm.ReadUnsetBatch(cursor, batch, 512);
        if (n == 0) {
            break;
        }
        actual.insert(actual.end(), batch, batch + n);
    }
    EXPECT_EQ(actual, expected);
}

TEST(Bitmap, AdaptiveSparsePreSortedFastPath) {
    using namespace milvus;
    constexpr size_t kUniverse = 1000000;
    constexpr size_t kCap = 20000;

    // Case 1: Strictly increasing contiguous runs (e.g. clustered scalar index IN hits).
    {
        auto sparse_bm = TargetBitmap::Adaptive(kUniverse, true, kCap, 1);
        std::vector<int32_t> expected;
        for (int run = 0; run < 10; ++run) {
            const int32_t base = run * 5000 + 100;
            for (int32_t off = 0; off < 120; ++off) {
                sparse_bm[base + off] = false;
                expected.push_back(base + off);
            }
        }
        std::vector<int32_t> actual;
        size_t cursor = 0;
        int32_t batch[256];
        while (size_t n = sparse_bm.ReadUnsetBatch(cursor, batch, 256)) {
            actual.insert(actual.end(), batch, batch + n);
        }
        EXPECT_EQ(actual, expected);
    }

    // Case 2: Almost sorted except duplicate/inversion near the end -> falls back cleanly.
    {
        auto sparse_bm = TargetBitmap::Adaptive(kUniverse, true, kCap, 1);
        std::vector<int32_t> expected;
        for (int32_t id = 100; id < 300; ++id) {
            sparse_bm[id] = false;
            expected.push_back(id);
        }
        sparse_bm[250] = false;
        sparse_bm[50] = false;
        expected.insert(expected.begin(), 50);

        std::vector<int32_t> actual;
        size_t cursor = 0;
        int32_t batch[256];
        while (size_t n = sparse_bm.ReadUnsetBatch(cursor, batch, 256)) {
            actual.insert(actual.end(), batch, batch + n);
        }
        EXPECT_EQ(actual, expected);
    }
}

TEST(Bitmap, AdaptiveSparseSetRangePreservesSparseAndPromotesOnCap) {
    using namespace milvus;
    constexpr size_t kUniverse = 500000;
    constexpr size_t kCap = 1000;

    // Ascending disjoint ranges within cap stay sparse and enumerable after flip.
    {
        bitset::ScopedSparseBitsetPolicy scope(kUniverse, kCap, 7);
        TargetBitmap bm(kUniverse);
        ASSERT_TRUE(bm.is_sparse());
        bm.set(100, 50, true);
        bm.set(5000, 120, true);
        bm.set(200000, 30, true);
        ASSERT_TRUE(bm.is_sparse());
        EXPECT_EQ(bm.count(), 200u);

        bm.flip();
        ASSERT_TRUE(bm.is_enumerable_filtered());
        std::vector<int32_t> got;
        size_t cursor = 0;
        int32_t buf[64];
        while (size_t n = bm.ReadUnsetBatch(cursor, buf, 64)) {
            got.insert(got.end(), buf, buf + n);
        }
        ASSERT_EQ(got.size(), 200u);
        EXPECT_EQ(got.front(), 100);
        EXPECT_EQ(got[49], 149);
        EXPECT_EQ(got[50], 5000);
        EXPECT_EQ(got.back(), 200029);
    }

    // Range exceeding cap promotes cleanly to dense with identical bit semantics.
    {
        bitset::ScopedSparseBitsetPolicy scope(kUniverse, kCap, 8);
        TargetBitmap bm(kUniverse);
        bm.set(10, 400, true);
        ASSERT_TRUE(bm.is_sparse());
        bm.set(1000, 700, true);
        EXPECT_FALSE(bm.is_sparse());
        EXPECT_EQ(bm.count(), 1100u);
        EXPECT_TRUE(bm[10]);
        EXPECT_TRUE(bm[409]);
        EXPECT_FALSE(bm[410]);
        EXPECT_TRUE(bm[1000]);
        EXPECT_TRUE(bm[1699]);
        EXPECT_FALSE(bm[1700]);
    }
}
