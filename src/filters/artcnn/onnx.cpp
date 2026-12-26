#include "onnx.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <map>
#include <set>
#include <stdexcept>
#include <string_view>

// The file is the user's and may be damaged or made to do harm. Everything
// below reads it through spans that end where it does, and copies weights only
// for a layer that has the right shape. The limits stop small files that ask
// for much memory.
//
// Field numbers are from onnx.proto (https://github.com/onnx/onnx).

namespace {

using Bytes = std::span<const uint8_t>;
using Name = std::string_view;

constexpr size_t kMaxFileBytes = size_t { 64 } << 20;
constexpr size_t kMaxNodes = 4096;
constexpr size_t kMaxLayers = 256;
constexpr size_t kMaxList = 16; // inputs or attributes of a node, dimensions

[[noreturn]] void fail(const std::string & why) {
    throw std::runtime_error(why);
}

// Names go into error messages, which have to be valid text.
std::string quoted(Name name) {
    std::string out(name.substr(0, 60));
    std::ranges::replace_if(
        out, [](char c) { return c < ' ' || c > '~'; }, '?');
    return "'" + out + "'";
}

template <typename T> void append(std::vector<T> & list, T item, size_t most) {
    if (list.size() >= most) {
        fail("it is too large a network");
    }
    list.push_back(std::move(item));
}

// ---------------------------------------------------------------------------
// Protobuf: a message is a list of numbered fields, each a number or bytes
// ---------------------------------------------------------------------------

struct Field {
    uint64_t number {};
    uint64_t value {};
    Bytes bytes;
    bool is_value {};

    [[nodiscard]] Name text() const {
        return { reinterpret_cast<const char *>(bytes.data()), bytes.size() };
    }
};

Bytes take(Bytes & from, uint64_t count) {
    if (count > from.size()) {
        fail("it is not an ONNX file, or damaged");
    }
    const Bytes out = from.first(static_cast<size_t>(count));
    from = from.subspan(static_cast<size_t>(count));
    return out;
}

uint64_t take_varint(Bytes & from) {
    uint64_t out = 0;
    for (int shift = 0; shift < 64; shift += 7) {
        const uint8_t byte = take(from, 1)[0];
        out |= static_cast<uint64_t>(byte & 0x7Fu) << shift;
        if (byte < 0x80) {
            return out;
        }
    }
    fail("it is not an ONNX file, or damaged");
}

bool take_field(Bytes & message, Field & field) {
    if (message.empty()) {
        return false;
    }
    const uint64_t key = take_varint(message);
    field = { .number = key >> 3, .is_value = (key & 7) == 0 };
    switch (key & 7) {
    case 0:
        field.value = take_varint(message);
        break;
    case 1:
        field.bytes = take(message, 8);
        break;
    case 2:
        field.bytes = take(message, take_varint(message));
        break;
    case 5:
        field.bytes = take(message, 4);
        break;
    default:
        fail("it is not an ONNX file, or damaged");
    }
    return true;
}

// A list of integers is either one field for each or one for all.
void take_ints(const Field & field, std::vector<int64_t> & out) {
    if (field.is_value) {
        append(out, static_cast<int64_t>(field.value), kMaxList);
    }
    for (Bytes rest = field.bytes; !rest.empty();) {
        append(out, static_cast<int64_t>(take_varint(rest)), kMaxList);
    }
}

// ---------------------------------------------------------------------------
// ONNX's messages, as far as ArtCNN needs them
// ---------------------------------------------------------------------------

struct Tensor {
    Name name;
    std::vector<int64_t> dims;
    uint64_t type {}; // 1 = float32, 10 = float16
    Bytes raw;
    Bytes floats; // float32 as one packed list
    Bytes ints;   // float16 as one packed list of varints
    bool elsewhere {};
};

struct Attribute {
    Name name;
    std::vector<int64_t> ints; // or a single one
    Name text;
};

struct Node {
    Name name;
    Name op;
    Name domain;
    std::vector<Name> inputs;
    std::vector<Name> outputs;
    std::vector<Attribute> attributes;
};

struct Port { // an input or output of the network
    Name name;
    uint64_t type {};
    std::vector<int64_t> dims; // -1 = any
};

struct Graph {
    std::vector<Node> nodes;
    std::map<Name, Tensor> tensors;
    std::vector<Port> inputs;
    std::vector<Port> outputs;
};

Tensor parse_tensor(Bytes message) {
    Tensor out;
    for (Field f; take_field(message, f);) {
        switch (f.number) {
        case 1:
            take_ints(f, out.dims);
            break;
        case 2:
            out.type = f.value;
            break;
        case 4:
            out.floats = f.bytes;
            break;
        case 5:
            out.ints = f.bytes;
            break;
        case 8:
            out.name = f.text();
            break;
        case 9:
            out.raw = f.bytes;
            break;
        case 14:
            out.elsewhere = f.value != 0;
            break;
        default:
            break;
        }
    }
    return out;
}

Attribute parse_attribute(Bytes message) {
    Attribute out;
    for (Field f; take_field(message, f);) {
        switch (f.number) {
        case 1:
            out.name = f.text();
            break;
        case 3:
        case 8:
            take_ints(f, out.ints);
            break;
        case 4:
            out.text = f.text();
            break;
        default:
            break;
        }
    }
    return out;
}

Node parse_node(Bytes message) {
    Node out;
    for (Field f; take_field(message, f);) {
        switch (f.number) {
        case 1:
            append(out.inputs, f.text(), kMaxList);
            break;
        case 2:
            append(out.outputs, f.text(), kMaxList);
            break;
        case 3:
            out.name = f.text();
            break;
        case 4:
            out.op = f.text();
            break;
        case 5:
            append(out.attributes, parse_attribute(f.bytes), kMaxList);
            break;
        case 7:
            out.domain = f.text();
            break;
        default:
            break;
        }
    }
    return out;
}

Port parse_port(Bytes message) {
    Port out;
    for (Field f; take_field(message, f);) {
        if (f.number == 1) {
            out.name = f.text();
        } else if (f.number == 2) {
            for (Field type; take_field(f.bytes, type);) {
                for (Field t; type.number == 1 && take_field(type.bytes, t);) {
                    if (t.number == 1) {
                        out.type = t.value;
                    }
                    for (Field d; t.number == 2 && take_field(t.bytes, d);) {
                        int64_t size = -1;
                        for (Field v; take_field(d.bytes, v);) {
                            if (v.number == 1) {
                                size = static_cast<int64_t>(v.value);
                            }
                        }
                        append(out.dims, size, kMaxList);
                    }
                }
            }
        }
    }
    return out;
}

Graph parse_graph(Bytes file) {
    Graph out;
    for (Field model; take_field(file, model);) {
        for (Field f; model.number == 7 && take_field(model.bytes, f);) {
            if (f.number == 1) {
                append(out.nodes, parse_node(f.bytes), kMaxNodes);
            } else if (f.number == 5) {
                const Tensor t = parse_tensor(f.bytes);
                if (out.tensors.size() >= kMaxNodes) {
                    fail("it is too large a network");
                }
                if (!out.tensors.emplace(t.name, t).second) {
                    fail(quoted(t.name) + " is in it twice");
                }
            } else if (f.number == 11) {
                append(out.inputs, parse_port(f.bytes), kMaxNodes);
            } else if (f.number == 12) {
                append(out.outputs, parse_port(f.bytes), kMaxNodes);
            }
        }
    }
    // Old files list the weights as inputs, too.
    std::erase_if(out.inputs, [&](const Port & port) {
        return out.tensors.contains(port.name);
    });
    return out;
}

// ---------------------------------------------------------------------------
// Weights
// ---------------------------------------------------------------------------

float half_to_float(uint16_t h) {
    const int exponent = (h >> 10) & 0x1F;
    const int mantissa = h & 0x3FF;
    if (exponent == 31) {
        return NAN; // infinite or not a number, both are refused
    }
    const float value =
        exponent == 0
            ? std::ldexp(static_cast<float>(mantissa), -24)
            : std::ldexp(static_cast<float>(mantissa + 1024), exponent - 25);
    return (h & 0x8000) != 0 ? -value : value;
}

// The caller has checked that a layer may have this shape, so it is small.
std::vector<float> read_weights(const Tensor & tensor, size_t count) {
    const std::string name = quoted(tensor.name);
    if (tensor.elsewhere) {
        fail(name + " is in another file, which is not supported");
    }
    if (tensor.type != 1 && tensor.type != 10) {
        fail(name + " is neither float32 nor float16");
    }
    std::vector<float> out(count);
    std::vector<uint16_t> halves(tensor.type == 10 ? count : 0);
    bool complete = true;
    if (tensor.type == 1) {
        const Bytes from = tensor.raw.empty() ? tensor.floats : tensor.raw;
        complete = from.size() == count * sizeof(float);
        if (complete) {
            std::memcpy(out.data(), from.data(), from.size());
        }
    } else if (!tensor.raw.empty()) {
        complete = tensor.raw.size() == count * sizeof(uint16_t);
        if (complete) {
            std::memcpy(halves.data(), tensor.raw.data(), tensor.raw.size());
        }
    } else {
        Bytes rest = tensor.ints;
        for (uint16_t & h : halves) {
            h = static_cast<uint16_t>(take_varint(rest));
        }
        complete = rest.empty();
    }
    if (!complete) {
        fail(name + " has more or fewer values than its shape says");
    }
    std::ranges::transform(halves, out.begin(), half_to_float);
    if (!std::ranges::all_of(out, [](float v) { return std::isfinite(v); })) {
        fail(name + " has infinite values or ones that are not numbers");
    }
    return out;
}

// ---------------------------------------------------------------------------
// The network
// ---------------------------------------------------------------------------

struct Allowed { // values of an attribute
    Name name;
    std::vector<int64_t> ints;
    std::vector<Name> texts;
};

// Follows the network from its input to its output. Each node of ArtCNN needs
// the one before it, so there is only one order that they can have in a file.
class Walk {
  public:
    explicit Walk(const Graph & graph) : graph_(graph) {
        for (const auto & [name, tensor] : graph.tensors) {
            made_.insert(name);
        }
    }

    RawModel run() {
        if (graph_.nodes.empty()) {
            fail("there is no network in it");
        }
        if (graph_.inputs.size() != 1 || graph_.outputs.size() != 1) {
            fail("it has " + std::to_string(graph_.inputs.size()) +
                 " inputs and " + std::to_string(graph_.outputs.size()) +
                 " outputs, not one each");
        }
        const Name input = graph_.inputs[0].name;
        make(input);
        const Name first = conv(input, { 1, 3 }, { 16, 32, 64, 96 });
        const int64_t width = model_.layers[0].out_c;
        Name last = first;
        bool relu = false; // has a block of C's
        while (true) {
            const Name block = last;
            last = conv(last, { width }, { width });
            if (op() == "Add") {
                last = node("Add", { last, first });
                break;
            }
            if (op() == "Relu" && model_.arch == 0) {
                last = node("Relu", { last });
                relu = true;
            } else if (op() == "Sigmoid" && !relu) {
                model_.arch = 1;
                last = conv(silu(last), { width }, { width });
                last = conv(silu(last), { width }, { width });
                last = node("Add", { last, block });
            } else {
                unexpected("a block of ArtCNN");
            }
            ++model_.num_blocks;
        }
        last = conv(last, { width }, { 1, 2, 3, 4 });

        model_.channels = static_cast<uint32_t>(width);
        model_.in_ch = model_.layers.front().in_c;
        model_.out_ch = model_.layers.back().out_c;
        model_.scale = op() == "DepthToSpace" ? 2 : 1;
        if (model_.scale == 2) {
            last =
                node("DepthToSpace", { last },
                     { { "blocksize", { 2 }, {} }, { "mode", {}, { "DCR" } } });
        }
        last = node("Clip", { last, constant(1, 0.0f), constant(2, 1.0f) });
        if (at_ != graph_.nodes.size()) {
            unexpected("the end of the network");
        }
        if (last != graph_.outputs[0].name) {
            fail("its output is not what the last node makes");
        }

        const std::string shape = std::to_string(model_.in_ch) + " to " +
                                  std::to_string(model_.out_ch) +
                                  (model_.scale == 2 ? " with" : " without") +
                                  " DepthToSpace";
        if (shape != "1 to 4 with DepthToSpace" &&
            shape != "1 to 1 without DepthToSpace" &&
            shape != "3 to 2 without DepthToSpace" &&
            shape != "3 to 3 without DepthToSpace") {
            fail("a network from " + shape + " is not supported");
        }
        check_port(graph_.inputs[0], model_.in_ch);
        check_port(graph_.outputs[0], model_.scale == 2 ? 1 : model_.out_ch);
        return std::move(model_);
    }

  private:
    [[nodiscard]] Name op() const {
        return at_ < graph_.nodes.size() ? graph_.nodes[at_].op : Name {};
    }

    [[nodiscard]] std::string describe() const {
        const Node & n = graph_.nodes[at_];
        const Name name =
            n.name.empty() && !n.outputs.empty() ? n.outputs[0] : n.name;
        return quoted(n.op) + " (node " + quoted(name) + ")";
    }

    [[noreturn]] void unexpected(const std::string & wanted) const {
        fail(at_ < graph_.nodes.size()
                 ? "it has " + describe() + " where " + wanted + " belongs"
                 : "it ends where " + wanted + " belongs");
    }

    void make(Name name) {
        if (!made_.insert(name).second) {
            fail(quoted(name) + " is in it twice");
        }
    }

    // Goes past the next node, if it is what the network has here and none of
    // its attributes changes what it does. Returns the name of its output.
    Name node(Name wanted, const std::vector<Name> & inputs,
              const std::vector<Allowed> & allowed = {}) {
        if (op() != wanted) {
            unexpected(std::string(wanted));
        }
        const Node & n = graph_.nodes[at_];
        // Only Add and Mul have two inputs, in any order.
        if (n.inputs != inputs &&
            !(inputs.size() == 2 &&
              n.inputs == std::vector<Name> { inputs[1], inputs[0] })) {
            fail(describe() + " does not have the inputs that ArtCNN's has");
        }
        if ((!n.domain.empty() && n.domain != "ai.onnx") ||
            n.outputs.size() != 1) {
            fail(describe() + " is not one of ArtCNN's");
        }
        for (const Attribute & a : n.attributes) {
            const auto rule =
                std::ranges::find(allowed, a.name, &Allowed::name);
            if (rule == allowed.end() || a.ints != rule->ints ||
                (rule->texts.empty()
                     ? !a.text.empty()
                     : std::ranges::count(rule->texts, a.text) == 0)) {
                fail(describe() + " has an unsupported " + quoted(a.name));
            }
        }
        if (wanted == "DepthToSpace" && attribute("blocksize") == nullptr) {
            fail(describe() + " has no 'blocksize'");
        }
        make(n.outputs[0]);
        ++at_;
        return n.outputs[0];
    }

    Name silu(Name from) {
        return node("Mul", { from, node("Sigmoid", { from }) });
    }

    // The next node's attribute, input or constant input, before node() has
    // checked the node.
    [[nodiscard]] const Attribute * attribute(Name name) const {
        const auto & all = graph_.nodes[at_].attributes;
        const auto it = std::ranges::find(all, name, &Attribute::name);
        return it == all.end() ? nullptr : &*it;
    }

    [[nodiscard]] const Tensor & tensor(size_t input) const {
        const auto & inputs = graph_.nodes[at_].inputs;
        const auto it = input < inputs.size()
                            ? graph_.tensors.find(inputs[input])
                            : graph_.tensors.end();
        if (it == graph_.tensors.end()) {
            fail(describe() + " needs a constant from the file as input " +
                 std::to_string(input));
        }
        return it->second;
    }

    [[nodiscard]] Name constant(size_t input, float value) const {
        if (op() != "Clip") {
            unexpected("Clip");
        }
        const Tensor & t = tensor(input);
        if (!t.dims.empty() || read_weights(t, 1)[0] != value) {
            fail(describe() + " does not limit to 0 and 1");
        }
        return t.name;
    }

    // A 3x3 convolution with stride 1 and one row or column of zeros around.
    Name conv(Name from, std::initializer_list<int64_t> in,
              std::initializer_list<int64_t> out) {
        if (op() != "Conv") {
            unexpected("Conv");
        }
        const Tensor & w = tensor(1);
        const Tensor & b = tensor(2);
        if (w.dims.size() != 4 || w.dims[2] != 3 || w.dims[3] != 3) {
            fail(describe() + " is not a 3x3 convolution");
        }
        if (std::ranges::count(in, w.dims[1]) == 0 ||
            std::ranges::count(out, w.dims[0]) == 0) {
            fail(describe() + " goes from " + std::to_string(w.dims[1]) +
                 " to " + std::to_string(w.dims[0]) +
                 " channels, which is not supported");
        }
        if (b.dims != std::vector<int64_t> { w.dims[0] }) {
            fail(describe() + " has a bias of the wrong shape");
        }
        const Attribute * same = attribute("auto_pad");
        if ((same == nullptr || same->text == "NOTSET") &&
            attribute("pads") == nullptr) {
            fail(describe() + " has no padding");
        }
        const Name made = node(
            "Conv", { from, w.name, b.name },
            { { "strides", { 1, 1 }, {} },
              { "dilations", { 1, 1 }, {} },
              { "group", { 1 }, {} },
              { "kernel_shape", { 3, 3 }, {} },
              { "pads", { 1, 1, 1, 1 }, {} },
              { "auto_pad", {}, { "NOTSET", "SAME_UPPER", "SAME_LOWER" } } });
        const auto out_c = static_cast<uint32_t>(w.dims[0]);
        const auto in_c = static_cast<uint32_t>(w.dims[1]);
        append(
            model_.layers,
            RawLayer { .out_c = out_c,
                       .in_c = in_c,
                       .weights = read_weights(w, size_t { out_c } * in_c * 9),
                       .bias = read_weights(b, out_c) },
            kMaxLayers);
        return made;
    }

    static void check_port(const Port & port, uint32_t channels) {
        if ((port.type != 0 && port.type != 1 && port.type != 10) ||
            (!port.dims.empty() &&
             (port.dims.size() != 4 ||
              (port.dims[1] != -1 && port.dims[1] != channels)))) {
            fail(quoted(port.name) + " is not an image with " +
                 std::to_string(channels) + " float channels");
        }
    }

    const Graph & graph_;
    size_t at_ {};
    std::set<Name> made_;
    RawModel model_;
};

} // namespace

std::string read_onnx(std::span<const uint8_t> file, RawModel & out) {
    try {
        const Graph graph = parse_graph(file);
        out = Walk(graph).run();
    } catch (const std::exception & e) {
        return e.what();
    }
    return {};
}

std::string read_onnx_file(const char * path, RawModel & out) {
    std::vector<uint8_t> file;
    try {
        // VapourSynth's strings are UTF-8 on every system.
        const std::filesystem::path name(
            reinterpret_cast<const char8_t *>(path));
        if (!std::filesystem::is_regular_file(name)) {
            return "there is no such file";
        }
        const auto size = std::filesystem::file_size(name);
        if (size > kMaxFileBytes) {
            return "it is larger than 64 MiB";
        }
        file.resize(static_cast<size_t>(size));
        std::ifstream in(name, std::ios::binary);
        if (!in.read(reinterpret_cast<char *>(file.data()),
                     static_cast<std::streamsize>(size))) {
            return "it can't be read";
        }
    } catch (const std::exception & e) {
        return e.what();
    }
    return read_onnx(file, out);
}
