#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "BSMR.hpp"
#include "Matrix.hpp"

namespace {
constexpr const char* source_commit = "2072fd187688242c978f4a452ee3ff255e4c28d7";

void check_cuda(cudaError_t status, const char* context) {
    if (status != cudaSuccess) {
        throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(status));
    }
}
}

int main(int argc, char** argv) {
    if (argc < 3 || argc > 4) {
        std::cerr << "usage: export-bsmr-rows MASK.smtx ROWS.json [alpha=0.3]\n";
        return 2;
    }
    try {
        size_t parsed = 0;
        const std::string alpha_string = argc == 4 ? argv[3] : "0.3";
        const float alpha = std::stof(alpha_string, &parsed);
        if (parsed != alpha_string.size() || !std::isfinite(alpha) || alpha < 0.0f || alpha > 1.0f) {
            throw std::runtime_error("alpha must be in [0, 1]");
        }
        sparseMatrix::CSR<float> mask;
        if (!mask.initializeFromMatrixFile(argv[1]) || !mask.row() || !mask.col() || !mask.nnz()) {
            throw std::runtime_error("expected a nonempty canonical CSR mask");
        }
        const auto& offsets = mask.rowOffsets();
        const auto& columns = mask.colIndices();
        if (offsets.size() != static_cast<size_t>(mask.row()) + 1 || offsets.front() != 0
            || offsets.back() != columns.size() || !std::is_sorted(offsets.begin(), offsets.end())) {
            throw std::runtime_error("invalid CSR offsets");
        }
        for (UIN row = 0; row < mask.row(); ++row) {
            UIN previous = 0;
            for (UIN index = offsets[row]; index < offsets[row + 1]; ++index) {
                const UIN column = columns[index];
                if (column >= mask.col() || (index != offsets[row] && column <= previous)) {
                    throw std::runtime_error("expected sorted and distinct in-bound CSR columns");
                }
                previous = column;
            }
        }

        // Context initialization and the mask file read are outside timing.
        check_cuda(cudaFree(nullptr), "initialize CUDA context");
        check_cuda(cudaDeviceSynchronize(), "synchronize before row reorder");
        BSMR planner;
        const auto start = std::chrono::steady_clock::now();
        planner.rowReordering(alpha, mask);
        check_cuda(cudaDeviceSynchronize(), "synchronize after row reorder");
        check_cuda(cudaGetLastError(), "native row reorder");
        const auto end = std::chrono::steady_clock::now();
        const double elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();
        if (!std::isfinite(planner.rowReorderingTime())) {
            throw std::runtime_error("native row timer returned a non-finite result");
        }

        std::vector<bool> seen(mask.row(), false);
        std::vector<UIN> order;
        order.reserve(mask.row());
        for (UIN row : planner.reorderedRows()) {
            if (row >= mask.row() || seen[row]) {
                throw std::runtime_error("native plan contains duplicate or out-of-bound row IDs");
            }
            seen[row] = true;
            if (offsets[row] != offsets[row + 1]) {
                order.push_back(row);
            }
        }
        const size_t active_rows = order.size();
        for (UIN row = 0; row < mask.row(); ++row) {
            if (offsets[row] == offsets[row + 1]) {
                order.push_back(row);
            } else if (!seen[row]) {
                throw std::runtime_error("native permutation omitted a nonempty row");
            }
        }
        if (order.size() != mask.row()) {
            throw std::runtime_error("incomplete row permutation");
        }
        std::ofstream out(argv[2]);
        out.exceptions(std::ios::badbit | std::ios::failbit);
        out << std::setprecision(12)
            << "{\n  \"source_commit\": \"" << source_commit << "\","
            << "\n  \"elapsed_ms\": " << elapsed_ms
            << ",\n  \"elapsed_scope\": \"synchronized row reorder wall time with a warm CUDA context; excludes file read, column reorder and export\","
            << "\n  \"native_row_internal_ms\": " << planner.rowReorderingTime()
            << ",\n  \"shape\": [" << mask.row() << ", " << mask.col() << "]"
            << ",\n  \"nnz\": " << mask.nnz() << ",\n  \"active_rows\": " << active_rows
            << ",\n  \"alpha\": " << alpha << ",\n  \"num_clusters\": " << planner.numClusters()
            << ",\n  \"row_order\": [";
        for (size_t position = 0; position < order.size(); ++position) {
            if (position) {
                out << ", ";
            }
            out << order[position];
        }
        out << "]\n}\n";
        out.close();
        return 0;
    } catch (const std::exception& exc) {
        std::cerr << "export-bsmr-rows: " << exc.what() << '\n';
        return 1;
    }
}
