#pragma once

#include <exception>
#include <initializer_list>
#include <iostream>

namespace articulus_test
{

    struct TestCase
    {
        const char* name;
        void (*function)();
    };

    inline int run_tests(const char* suite_name, std::initializer_list<TestCase> tests)
    {
        bool failed = false;
        for (const TestCase& test : tests) {
            try {
                test.function();
                std::cout << "[PASS] " << suite_name << " / " << test.name << '\n';
            } catch (const std::exception& error) {
                failed = true;
                std::cerr << "[FAIL] " << suite_name << " / " << test.name << ": " << error.what()
                          << '\n';
            }
        }
        if (!failed) {
            std::cout << suite_name << " passed\n";
            return 0;
        }
        return 1;
    }

} // namespace articulus_test
