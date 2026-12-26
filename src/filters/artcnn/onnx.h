#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

// Reads ArtCNN's networks from ONNX files. It knows nothing of VapourSynth and
// Vulkan, so that a fuzzer can call it alone.

struct RawLayer {
    uint32_t out_c {};
    uint32_t in_c {};
    std::vector<float> weights; // OIHW [out_c][in_c][9]
    std::vector<float> bias;    // [out_c]
};

// C: Conv, n x (Conv, Relu), Conv + the first Conv's output, Conv.
// R: Conv, n x (Conv, SiLU, Conv, SiLU, Conv + the block's input),
//    Conv + the first Conv's output, Conv.
// Both end with an optional DepthToSpace and a Clip to 0..1.
struct RawModel {
    uint32_t arch {};     // 0 = C, 1 = R
    uint32_t channels {}; // 16, 32, 64 or 96
    uint32_t num_blocks {};
    uint32_t in_ch {};  // 1 or 3
    uint32_t out_ch {}; // 4 with DepthToSpace, else 1, 2 or 3
    uint32_t scale {};  // 2 with DepthToSpace, else 1
    std::vector<RawLayer> layers;
};

// Both return what is wrong with the file, or nothing.
std::string read_onnx(std::span<const uint8_t> file, RawModel & out);
std::string read_onnx_file(const char * path, RawModel & out);
