/*
Prot-LOC on Raspberry Pi Pico 2
Prompts user for a protein sequence and runs inference.

Drop-in Replacement for main.cpp at executorch/examples/raspberry_pi/pico2/
For original code, see: "https://github.com/pytorch/executorch/blob/v1.1.0/examples/raspberry_pi/pico2/main.cpp"
 */


// Model data
#include "model_pte.h"

// Pico includes
#include "pico/stdio_usb.h"
#include "pico/stdlib.h"

// Executorch includes
#include <executorch/extension/data_loader/buffer_data_loader.h>
#include <executorch/runtime/core/portable_type/scalar_type.h>
#include <executorch/runtime/executor/memory_manager.h>
#include <executorch/runtime/executor/method.h>
#include <executorch/runtime/executor/program.h>
#include <executorch/runtime/platform/runtime.h>
#include <executorch/runtime/core/portable_type/half.h>

// Std c++ includes
#include <memory>
#include <iostream>
#include <string>
#include <unordered_map>
#include <array>
#include <algorithm> // Required for std::min

using namespace executorch::runtime;
using executorch::aten::Tensor;
using executorch::aten::TensorImpl;
using ScalarType = executorch::runtime::etensor::ScalarType;
using executorch::runtime::runtime_init;

constexpr int max_len = 512;
constexpr int num_classes = 6;

// Prepare vocab
std::unordered_map<char, std::int64_t> vocab = {
    {'L', 1},
    {'A', 2},
    {'G', 3},
    {'V', 4},
    {'E', 5},
    {'S', 6},
    {'I', 7},
    {'K', 8},
    {'R', 9},
    {'D', 10},
    {'T', 11},
    {'P', 12},
    {'N', 13},
    {'Q', 14},
    {'F', 15},
    {'Y', 16},
    {'M', 17},
    {'H', 18},
    {'C', 19},
    {'W', 20},
    {'X', 21}
};

// Prepare classes
std::unordered_map<int, std::string> classes = {
    {0, "Carbonic Anyhdrase"},
    {1, "Isomerase"},
    {2, "Kinase"},
    {3, "Phosphatase"},
    {4, "Protease"},
    {5, "Receptor"}
};

bool load_and_prepare_model(std::unique_ptr<Program>& program_ptr, std::unique_ptr<Method>& method_ptr, MemoryManager& memory_manager) {

    // Load model program
    executorch::extension::BufferDataLoader loader(model_pte, model_pte_len);
    auto program_result = Program::load(&loader);
    if (!program_result.ok()) {
        printf("Failed to load model!\n");
        return false;
    }
    program_ptr = std::make_unique<Program>(std::move(*program_result));

    // Load methods
    auto method_name_result = program_ptr->get_method_name(0);
    auto method_result = program_ptr->load_method(*method_name_result, &memory_manager);
    if (!method_result.ok()) {
        printf("Failed to load method: error %d\n", (int)method_result.error());
        return false;
    }
    method_ptr = std::make_unique<Method>(std::move(*method_result));

    printf("Successfully loaded the model!\n");
    return true;
}

bool run_inference(Method& method) {

    // Prompt the user for input
    std::string sequence;
    std::cout << "Enter an AA Sequence: ";
    std::cin >> sequence;

    // Clean the string (remove whitespaces and control characters)
    sequence.erase(std::remove_if(sequence.begin(), sequence.end(),
        [](unsigned char c) { return std::isspace(c) || std::iscntrl(c); }),
        sequence.end());

    // Uppercase characters
    std::transform(sequence.begin(), sequence.end(), sequence.begin(),
        [](unsigned char c){ return std::toupper(c); });

    if (sequence.empty()) {
        printf("Error: Sequence is empty!\n");
        return false;
    }

    // Check input for non-alpha characters
    for (char c : sequence) {
        if (!std::isalpha(static_cast<unsigned char>(c))) {
            printf("Error: Input contains non-alpha characters! (ASCII: %d)\n", c);
            return false;
        }
    }

    // Map AA IDs to integers
    std::array<std::int64_t, max_len> input_data = {0}; // Set all elements to zero
    std::size_t loopLimit = std::min(sequence.length(), static_cast<size_t>(max_len));

    for (std::size_t i = 0; i < loopLimit; ++i) {
        char c = sequence[i];
        auto id = vocab.find(c);

        if (id != vocab.end()) {
            // Insert the mapped value
            input_data[i] = id->second;
        } else {
            // If character not found, assign Unknown (X).
            input_data[i] = static_cast<std::int64_t>(21);
        }
    }

    // Create input tensor
    TensorImpl::SizesType input_sizes[2] = {1, max_len};
    TensorImpl::DimOrderType dim_order[2] = {0, 1};

    TensorImpl input_impl(
        ScalarType::Long,
        2, // 2 dimensions: [batch, length]
        input_sizes, // [1, max_len]
        input_data.data(),
        dim_order);
    Tensor input(&input_impl);

    // Set input and run inference
    printf("Running inference...\n");

    auto result = method.set_input(input, 0);
    if (result != Error::Ok) {
        printf("Failed to set input: error %d\n", (int)result);
        return false;
    }

    result = method.execute();
    if (result != Error::Ok) {
        printf("Failed to execute: error %d\n", (int)result);
        return false;
    }

    // Extract tensor from EValue
    auto output_evalue = method.get_output(0);
    Tensor output = output_evalue.toTensor();

    // Extract data as Half instead of float
    executorch::aten::Half* output_data = output.mutable_data_ptr<executorch::aten::Half>();

    // Find classes above threshold
    std::array<int, num_classes> labels = {0};
    std::array<float, num_classes> float_probs = {0.0f}; // Array to hold the casted float32 values

    for (int i = 0; i < num_classes; ++i) {
        // Cast Half to float for comparisons and safe printf formatting
        float_probs[i] = static_cast<float>(output_data[i]);
        if (float_probs[i] >= 0.5f) {
            labels[i] = 1;
        }
    }

    // Display results
    printf("Predicted Labels:\n");
    for (int i = 0; i < num_classes; ++i) {
        if (labels[i] == 1) {
            printf("%s: %.2f\n", classes[i].c_str(), float_probs[i]);
        }
    }

    return true;
}


int executor_runner() {

    // Enable I/O on Pico
    stdio_init_all();
    while (!stdio_usb_connected()) { // Wait for USB
        sleep_ms(100);
    }

    // Allocate memory for program and activations
    static uint8_t method_allocator_pool[64 * 1024]; // 64 KB
    static uint8_t activation_pool[192 * 1024]; // 192 KB

    MemoryAllocator method_allocator(
      sizeof(method_allocator_pool), method_allocator_pool);
      method_allocator.enable_profiling("method allocator");
      Span<uint8_t> memory_planned_buffers[1]{
      {activation_pool, sizeof(activation_pool)}};
    HierarchicalAllocator planned_memory({memory_planned_buffers, 1});
    MemoryManager memory_manager(&method_allocator, &planned_memory);

    std::unique_ptr<Program> program_ptr;
    std::unique_ptr<Method> method_ptr;

    if (!load_and_prepare_model(program_ptr, method_ptr, memory_manager)) {
        printf("Failed to load and prepare model\n");
    return 1;
    }
    if (!run_inference(*method_ptr)) {
        printf("Failed to run inference\n");
    return 1;
    }

    return 0;
}

int main() {
  return executor_runner();
}