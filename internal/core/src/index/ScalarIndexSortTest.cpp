#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "bitset/bitset.h"
#include "common/Tracer.h"
#include "common/TracerBase.h"
#include "common/Types.h"
#include "gtest/gtest.h"
#include "index/Meta.h"
#include "index/ScalarIndexSort.h"
#include "milvus-storage/filesystem/fs.h"
#include "pb/common.pb.h"
#include "storage/ChunkManager.h"
#include "storage/FileManager.h"
#include "storage/ThreadPools.h"
#include "storage/Types.h"
#include "storage/Util.h"
#include "test_utils/Constants.h"
#include "test_utils/TmpPath.h"
#include "test_utils/storage_test_utils.h"

using namespace milvus;
using namespace milvus::index;

static storage::FileManagerContext
CreateScalarSortTestFileManagerContext() {
    storage::StorageConfig storage_config;
    storage_config.storage_type = "local";
    storage_config.root_path = TestLocalPath;
    auto chunk_manager = storage::CreateChunkManager(storage_config);
    auto fs = storage::InitArrowFileSystem(storage_config);
    storage::FieldDataMeta field_meta{1, 2, 3, 101};
    field_meta.field_schema.set_data_type(proto::schema::DataType::Int64);
    storage::IndexMeta index_meta{3, 101, 1000, 10000};
    storage::FileManagerContext ctx(field_meta, index_meta, chunk_manager, fs);
    return ctx;
}

void
test_stlsort_for_range(
    const std::vector<int64_t>& data,
    DataType data_type,
    bool enable_mmap,
    std::function<TargetBitmap(
        const std::shared_ptr<ScalarIndexSort<int64_t>>&)> exec_expr,
    const std::vector<bool>& expected_result) {
    size_t nb = data.size();
    std::vector<std::string> index_files;
    {
        Config config;

        auto index = std::make_shared<index::ScalarIndexSort<int64_t>>(
            CreateScalarSortTestFileManagerContext());
        index->Build(nb, data.data());

        auto create_index_result = index->UploadUnified({});
        index_files = create_index_result->GetIndexFiles();
    }
    {
        Config config;
        config[milvus::index::ENABLE_MMAP] = enable_mmap;
        config[milvus::LOAD_PRIORITY] =
            milvus::proto::common::LoadPriority::HIGH;
        config["index_files"] = index_files;

        auto index = std::make_shared<index::ScalarIndexSort<int64_t>>(
            CreateScalarSortTestFileManagerContext());
        index->LoadUnified(config);

        auto cnt = index->Count();
        ASSERT_EQ(cnt, nb);
        auto bitset = exec_expr(index);
        for (size_t i = 0; i < nb; i++) {
            ASSERT_EQ(bitset[i], expected_result[i]);
        }
    }
}
TEST(StlSortIndexTest, TestRange) {
    std::vector<int64_t> data = {10, 2, 6, 5, 9, 3, 7, 8, 4, 1};
    {
        std::vector<bool> expected_result = {
            false, false, true, true, false, true, true, false, true, false};
        auto exec_expr =
            [](const std::shared_ptr<ScalarIndexSort<int64_t>>& index) {
                return index->Range(3, true, 7, true);
            };

        test_stlsort_for_range(
            data, DataType::INT64, false, exec_expr, expected_result);

        test_stlsort_for_range(
            data, DataType::INT64, true, exec_expr, expected_result);
    }

    {
        std::vector<bool> expected_result(data.size(), false);
        auto exec_expr =
            [](const std::shared_ptr<ScalarIndexSort<int64_t>>& index) {
                return index->Range(10, false, 70, true);
            };

        test_stlsort_for_range(
            data, DataType::INT64, false, exec_expr, expected_result);

        test_stlsort_for_range(
            data, DataType::INT64, true, exec_expr, expected_result);
    }
}

TEST(StlSortIndexTest, TestIn) {
    std::vector<int64_t> data = {10, 2, 6, 5, 9, 3, 7, 8, 4, 1};
    std::vector<bool> expected_result = {
        false, false, false, true, false, true, true, false, false, false};

    std::vector<int64_t> values = {3, 5, 7};

    auto exec_expr =
        [&values](const std::shared_ptr<ScalarIndexSort<int64_t>>& index) {
            return index->In(values.size(), values.data());
        };
    test_stlsort_for_range(
        data, DataType::INT64, false, exec_expr, expected_result);

    test_stlsort_for_range(
        data, DataType::INT64, true, exec_expr, expected_result);
}

TEST(StlSortIndexTest, MmapByteSizeCountsValidBitsetOnce) {
    constexpr size_t kAlignment = 32;
    constexpr uint64_t kMmapIndexPadding = 1;
    const std::vector<int64_t> data = {
        10, 2, 6, 5, 9, 3, 7, 8, 4, 1, 11, 12, 13};

    std::vector<std::string> index_files;
    {
        auto index = std::make_shared<index::ScalarIndexSort<int64_t>>(
            CreateScalarSortTestFileManagerContext());
        index->Build(data.size(), data.data());

        auto create_index_result = index->UploadUnified({});
        index_files = create_index_result->GetIndexFiles();
    }

    auto index = std::make_shared<index::ScalarIndexSort<int64_t>>(
        CreateScalarSortTestFileManagerContext());
    Config config;
    config[milvus::index::ENABLE_MMAP] = true;
    config[milvus::LOAD_PRIORITY] = milvus::proto::common::LoadPriority::HIGH;
    config["index_files"] = index_files;
    index->LoadUnified(config);

    auto index_data_bytes = data.size() * sizeof(IndexStructure<int64_t>);
    auto aligned_data_bytes =
        ((index_data_bytes + kAlignment - 1) / kAlignment) * kAlignment;
    TargetBitmap valid_bitset(data.size(), true);
    auto expected_byte_size = aligned_data_bytes + kMmapIndexPadding +
                              data.size() * sizeof(int32_t) +
                              valid_bitset.size_in_bytes();

    ASSERT_EQ(index->ByteSize(), static_cast<int64_t>(expected_byte_size));
}

// V2 compat test removed: kScalarIndexUseV3 flag deleted,
// Upload()/Load() now always route to V3 paths.

TEST(StlSortIndexTest, GuidedLargeInSortedAndUnsortedAndHasNull) {
    constexpr size_t kRows = 5000;
    // Physically sorted values with varying group sizes (1, 17, 130 rows) to
    // exercise block_values_ L2 guide, galloping across >64-row blocks, and
    // is_value_partitioned_identity_ contiguous sparse range emission.
    std::vector<int64_t> sorted_data;
    sorted_data.reserve(kRows);
    int64_t cur_val = 10;
    while (sorted_data.size() < kRows) {
        const size_t run = (cur_val % 30 == 0) ? 135 : ((cur_val % 20 == 0) ? 1 : 17);
        const size_t take = std::min(run, kRows - sorted_data.size());
        sorted_data.insert(sorted_data.end(), take, cur_val);
        cur_val += 10;
    }

    auto sorted_idx = std::make_shared<index::ScalarIndexSort<int64_t>>(
        CreateScalarSortTestFileManagerContext());
    sorted_idx->Build(sorted_data.size(), sorted_data.data());
    EXPECT_FALSE(sorted_idx->HasNull());

    // Round-trip through V3 LoadUnified (mmap=true) to verify LoadEntries metadata.
    auto uploaded = sorted_idx->UploadUnified({});
    auto loaded_sorted = std::make_shared<index::ScalarIndexSort<int64_t>>(
        CreateScalarSortTestFileManagerContext());
    Config load_cfg;
    load_cfg[milvus::index::ENABLE_MMAP] = true;
    load_cfg[milvus::LOAD_PRIORITY] = milvus::proto::common::LoadPriority::HIGH;
    load_cfg["index_files"] = uploaded->GetIndexFiles();
    loaded_sorted->LoadUnified(load_cfg);
    EXPECT_FALSE(loaded_sorted->HasNull());

    std::vector<int64_t> query_vals = {
        -100, 10, 20, 30, 150, 300, 305, 900, 1500, 999999};
    {
        milvus::bitset::ScopedSparseBitsetPolicy scope(kRows, 2000, 1);
        auto bm = loaded_sorted->In(query_vals.size(), query_vals.data());
        EXPECT_TRUE(bm.is_sparse());
        for (size_t i = 0; i < kRows; ++i) {
            const bool want = std::find(query_vals.begin(),
                                        query_vals.end(),
                                        sorted_data[i]) != query_vals.end();
            ASSERT_EQ(bm[i], want) << "mismatch at row " << i;
        }
    }

    auto not_in_bm = loaded_sorted->NotIn(query_vals.size(), query_vals.data());
    for (size_t i = 0; i < kRows; ++i) {
        const bool want = std::find(query_vals.begin(),
                                    query_vals.end(),
                                    sorted_data[i]) == query_vals.end();
        ASSERT_EQ(not_in_bm[i], want) << "NotIn mismatch at row " << i;
    }

    // Unsorted + nullable index exercises non-identity guided search and HasNull()==true.
    std::vector<int64_t> unsorted_data = sorted_data;
    for (size_t i = 0; i + 1 < kRows; i += 3) {
        std::swap(unsorted_data[i], unsorted_data[kRows - 1 - i]);
    }
    std::vector<uint8_t> valid_u8(kRows, 1);
    valid_u8[7] = 0;
    valid_u8[1024] = 0;
    auto nullable_idx = std::make_shared<index::ScalarIndexSort<int64_t>>(
        CreateScalarSortTestFileManagerContext());
    nullable_idx->Build(unsorted_data.size(),
                        unsorted_data.data(),
                        reinterpret_cast<const bool*>(valid_u8.data()));
    EXPECT_TRUE(nullable_idx->HasNull());
    auto bm_unsorted = nullable_idx->In(query_vals.size(), query_vals.data());
    for (size_t i = 0; i < kRows; ++i) {
        const bool want =
            valid_u8[i] && (std::find(query_vals.begin(),
                                      query_vals.end(),
                                      unsorted_data[i]) != query_vals.end());
        ASSERT_EQ(bm_unsorted[i], want) << "unsorted mismatch at row " << i;
    }
}
