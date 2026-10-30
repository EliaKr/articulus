#pragma once

#include <cstring>
#include <exception>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <string>
#include <vector>

namespace articulus_test
{

    // One independently reported check. A failing case does not stop the other cases of its
    // family; float/double and SIMD-width variants are separate cases.
    struct TestCase
    {
        std::string name;
        std::function<void()> function;
    };

    using TestCases = std::vector<TestCase>;

    // A named group of cases, normally one source file (`aba_tests.cpp` is family `aba`). CMake
    // registers one CTest test per family, passing the family name as the first argument.
    struct TestFamily
    {
        const char* name;
        TestCases (*cases)();
    };

    // Usage: <executable> [--list | <family> [<case substring>]]. With no argument every family
    // runs; an unknown family is an error, so a family registered in CMake but missing here fails.
    inline int run_tests(
        const char* suite_name, std::initializer_list<TestFamily> families, int argc, char** argv)
    {
        const char* family_filter = argc > 1 ? argv[1] : nullptr;
        const char* case_filter = argc > 2 ? argv[2] : nullptr;
        if (family_filter != nullptr && std::strcmp(family_filter, "--list") == 0) {
            for (const TestFamily& family : families) {
                std::cout << family.name << '\n';
                for (const TestCase& test : family.cases()) {
                    std::cout << "  " << test.name << '\n';
                }
            }
            return 0;
        }

        bool failed = false;
        int ran = 0;
        for (const TestFamily& family : families) {
            if (family_filter != nullptr && std::strcmp(family_filter, family.name) != 0) {
                continue;
            }
            for (const TestCase& test : family.cases()) {
                if (case_filter != nullptr && test.name.find(case_filter) == std::string::npos) {
                    continue;
                }
                ++ran;
                try {
                    test.function();
                    std::cout << "[PASS] " << family.name << " / " << test.name << '\n';
                } catch (const std::exception& error) {
                    failed = true;
                    std::cerr << "[FAIL] " << family.name << " / " << test.name << ": "
                              << error.what() << '\n';
                }
            }
        }
        if (ran == 0) {
            std::cerr << suite_name << ": no test case matches the given filter\n";
            return 1;
        }
        if (!failed) {
            std::cout << suite_name << ": " << ran << " cases passed\n";
            return 0;
        }
        return 1;
    }

} // namespace articulus_test
