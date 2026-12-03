// test_csv_log_cpu.cpp — checks csv_append and csv_quote on a CPU, no GPU needed.
//
// Cases: new file gets header + row; a second and third call (later passes)
// append rows without repeating the header; an existing empty file still gets
// the header; plain fields stay unquoted; commas, quotes and newlines are quoted
// with inner quotes doubled.
//
// Build:  g++ -O2 -std=c++17 -Wall -Wextra -I common tests/test_csv_log_cpu.cpp -o test_csv_log_cpu
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

#include "csv_log.h"

static int failures = 0;

/// Prints PASS/FAIL for one comparison and counts failures.
static void expect(const char* label, const std::string& got, const std::string& want)
{
    if (got == want) {
        std::printf("PASS %s\n", label);
    } else {
        std::printf("FAIL %s:\n  got  [%s]\n  want [%s]\n", label, got.c_str(), want.c_str());
        ++failures;
    }
}

static std::string slurp(const char* path)
{
    std::ifstream in(path, std::ios::binary);
    std::ostringstream s;
    s << in.rdbuf();
    return s.str();
}

int main()
{
    const char* path = "test_csv_log_tmp.csv";
    const char* header = "question,d,median_ms";

    std::remove(path);
    csv_append(path, header, "q3,1024,0.5");
    expect("new file: header then row", slurp(path), "question,d,median_ms\nq3,1024,0.5\n");

    csv_append(path, header, "q3,2048,0.9");
    csv_append(path, header, "q3,1024,0.6");
    expect("later passes: header written once",
           slurp(path), "question,d,median_ms\nq3,1024,0.5\nq3,2048,0.9\nq3,1024,0.6\n");

    std::remove(path);
    { std::ofstream touch(path); }  // exists but empty, as after `: > file`
    csv_append(path, header, "q3,1,0.1");
    expect("existing empty file: header written", slurp(path), "question,d,median_ms\nq3,1,0.1\n");
    std::remove(path);

    expect("plain field unquoted", csv_quote("Tesla T4"), "Tesla T4");
    expect("empty field unquoted", csv_quote(""), "");
    expect("comma quoted", csv_quote("T4, rev 2"), "\"T4, rev 2\"");
    expect("quote doubled", csv_quote("NVIDIA \"X\""), "\"NVIDIA \"\"X\"\"\"");
    expect("newline quoted", csv_quote("a\nb"), "\"a\nb\"");

    std::printf("%s: %d failing case(s)\n", failures ? "FAIL" : "ALL PASS", failures);
    return failures ? 1 : 0;
}
