#pragma once
// Host image decoding, base64/data-URI handling, Lanczos-3 resampling, and exact
// Muse-Glimmer-1.5 vision preprocessing + geometry builders (zero GPU dependencies).
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace axd::vision {

struct RgbImage {
  int width = 0;
  int height = 0;
  std::vector<uint8_t> rgb;  // [height * width * 3], packed RGB uint8
};

struct PreprocessedImage {
  int grid_t = 1;
  int grid_h = 0;
  int grid_w = 0;
  int num_patches = 0;        // grid_t * grid_h * grid_w
  int num_merged_tokens = 0;  // num_patches / (merge_size * merge_size)
  int patch_dim = 0;          // temporal_patch_size * 3 * patch_size * patch_size (1176)
  // Row-major [num_patches, patch_dim], normalized to [-1, 1], laid out (t, c, py, px).
  std::vector<float> pixel_values;
};

struct VisionGridGeometry {
  int num_patches = 0;
  int num_merged_tokens = 0;
  int head_dim = 96;
  // Bilinear 4-tap position-embedding interpolation into [pos_side * pos_side] table
  std::vector<int32_t> interp_indices;  // [num_patches * 4]
  std::vector<float> interp_weights;    // [num_patches * 4]
  // Windowed attention permutation & inverse
  std::vector<int32_t> window_index;          // [num_patches]
  std::vector<int32_t> reverse_window_index;  // [num_patches]
  std::vector<int32_t> cu_full_seqlens;       // [num_images + 1]
  std::vector<int32_t> cu_window_seqlens;     // [num_windows + 1]
  // 2D Axial RoPE tables in windowed token order: [num_patches, head_dim]
  std::vector<float> rope_cos;
  std::vector<float> rope_sin;
  // Pixel-shuffle gather permutation: [num_patches]
  std::vector<int32_t> pixel_shuffle_index;
};

// Decode RFC 4648 base64 string (ignores ASCII whitespace).
std::vector<uint8_t> base64_decode(std::string_view b64);

// Decode PNG / JPEG / BMP / GIF / TGA / PNM bytes into packed RGB uint8.
RgbImage decode_image_bytes(std::span<const uint8_t> bytes);

// Load an image from:
//   - "data:image/...;base64,<payload>" data URI
//   - "file:///path/to/img.png" or local filesystem path (only when `allow_local_files == true`)
RgbImage load_image_from_source(std::string_view src, bool allow_local_files = true);

// Exact port of `MuseGlimmerImageProcessor.smart_resize`.
// Returns (resized_height, resized_width) divisible by `factor = patch_size * merge_size`.
std::pair<int, int> smart_resize_muse(int height, int width, int factor = 28, int max_tokens = 4096);

// Separable 2-pass Lanczos-3 antialiased RGB resize matching PIL/torchvision LANCZOS.
// Returns [dst_h * dst_w * 3] float values in [0, 255].
std::vector<float> lanczos3_resize_rgb_f32(const RgbImage& img, int dst_h, int dst_w);

// Exact port of `MuseGlimmerImageProcessor._preprocess`:
// smart_resize -> Lanczos-3 -> rescale(1/255) + normalize(0.5, 0.5) -> (T, C, P, P) patchify.
PreprocessedImage preprocess_muse_image(const RgbImage& img,
                                        int patch_size = 14,
                                        int temporal_patch_size = 2,
                                        int merge_size = 2,
                                        int max_image_tokens = 4096);

// Exact port of `MuseGlimmerVisionModel` precomputed indices & 2D axial RoPE tables.
VisionGridGeometry build_muse_vision_geometry(int grid_h,
                                              int grid_w,
                                              int pos_side = 32,
                                              int patch_size = 14,
                                              int merge_size = 2,
                                              int head_dim = 96,
                                              float rope_theta = 10000.0f);

}  // namespace axd::vision
