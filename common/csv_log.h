/**
 * @file csv_log.h
 * @brief Appends timing rows to a CSV file, writing the header only once.
 *
 * Every sweep (Q1 --time, Q2b and Q3 --sweep) calls csv_append once per row.
 * Repeated passes (forward, then --reverse) append to the same file under a
 * single header line, which is what plot.py and scripts/final_sweep.sh expect.
 * Plain C++ (no CUDA), so it is tested on a CPU: tests/test_csv_log_cpu.cpp.
 */
#pragma once

#include <cstdio>
#include <cstdlib>
#include <string>

/**
 * @brief Appends one row to path, writing header first if the file is new or empty.
 *
 * The empty check is fseek to the end, then ftell == 0 (portable; the position
 * right after fopen in "a+" mode is not specified the same way everywhere).
 *
 * @param path    CSV file; created if missing.
 * @param header  Column names without trailing newline, written only into an empty file.
 * @param row     One data row without trailing newline; fields already quoted if needed.
 * @note On fopen failure prints perror(path) and exits 1: losing timing rows silently is worse.
 */
inline void csv_append(const char* path, const char* header, const std::string& row)
{
    std::FILE* f = std::fopen(path, "a+");
    if (!f) {
        std::perror(path);
        std::exit(1);
    }
    std::fseek(f, 0, SEEK_END);
    if (std::ftell(f) == 0) std::fprintf(f, "%s\n", header);
    std::fprintf(f, "%s\n", row.c_str());
    std::fclose(f);
}

/**
 * @brief Quotes a CSV field when it contains a comma, a double quote or a newline.
 *
 * Inner double quotes are doubled (RFC 4180), e.g. GPU names such as
 * `NVIDIA "X", rev 2` become `"NVIDIA ""X"", rev 2"`.
 *
 * @param field  Raw field text.
 * @return       field unchanged, or quoted and escaped.
 */
inline std::string csv_quote(const std::string& field)
{
    if (field.find_first_of(",\"\n") == std::string::npos) return field;
    std::string out = "\"";
    for (char c : field) {
        if (c == '"') out += '"';
        out += c;
    }
    return out + "\"";
}
