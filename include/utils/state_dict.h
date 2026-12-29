#pragma once

#include <string>

#include <torch/torch.h>

// Loads a Python state dict, i.e. a file written with
//     torch.save(dict(model.state_dict()), path)
// into a C++ module whose parameter / buffer names match the Python model.
// Throws if a tensor of the module is missing in the file or has another shape;
// entries of the file the module does not have are ignored.
void loadStateDict(torch::nn::Module& module, const std::string& path);
