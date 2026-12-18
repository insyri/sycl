#include <sycl/sycl.hpp>
#include <iostream>
#include <vector>

int main() {
    constexpr size_t N = 1 << 20;
    std::vector<float> a(N, 1.0f), b(N, 2.0f), c(N, 0.0f);

    sycl::queue q{sycl::gpu_selector_v};
    std::cout << "Running on: "
              << q.get_device().get_info<sycl::info::device::name>() << "\n";

    {
        sycl::buffer<float> bufA(a), bufB(b), bufC(c);
        q.submit([&](sycl::handler& h) {
            sycl::accessor A(bufA, h, sycl::read_only);
            sycl::accessor B(bufB, h, sycl::read_only);
            sycl::accessor C(bufC, h, sycl::write_only, sycl::no_init);
            h.parallel_for(sycl::range<1>(N), [=](sycl::id<1> i) {
                C[i] = A[i] + B[i];
            });
        });
    } // buffers go out of scope -> results copied back to c

    for (size_t i = 0; i < N; ++i)
        if (c[i] != 3.0f) { std::cout << "FAIL at " << i << "\n"; return 1; }
    std::cout << "PASS\n";
}