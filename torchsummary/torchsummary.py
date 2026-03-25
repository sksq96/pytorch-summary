from collections import OrderedDict
from typing import Any, List

import numpy as np
import torch
import torch.nn as nn
from torch.autograd import Variable


def extract_shapes(x: Any) -> List[List[int]]:
    """Extract all tensor shapes from nested structures.

    Args:
        x (Any): Input which can be a tensor, list, tuple, or dict.

    Returns:
        List[List[int]]: A list of shapes, where each shape is represented as a list of integers.
    """
    shapes = []

    if torch.is_tensor(x):
        shapes.append(list(x.size()))
    elif isinstance(x, dict):
        for v in x.values():
            shapes.extend(extract_shapes(v))
    elif isinstance(x, (list, tuple)):
        for v in x:
            shapes.extend(extract_shapes(v))

    return shapes


def format_shapes(
    layer_name: str, shapes: list, nb_params: torch.Tensor, width: int
) -> str:
    """Generate formatted string for layer shapes.

    Args:
        layer_name (str): _name of the layer
        shapes (list): _list of shapes_
        nb_params (torch.Tensor): _number of parameters_
        width (int): _maximum width of layer names for dynamic formatting_

    Returns:
        str: Formatted string representing the layer, its shapes and number of parameters.
    """
    lines = []
    for i, s in enumerate(shapes):
        if i == 0:
            line = "{:>{w1}}  {:>25} {:>15}".format(
                layer_name,
                "[" + str(s) + ("," if len(shapes) > 1 else "]"),
                nb_params,
                w1=width,
            )
        elif i == len(shapes) - 1:
            line = "{:>{w1}}  {:>25} {:>15}".format("", str(s) + "]", "", w1=width)
        else:
            line = "{:>{w1}}  {:>25} {:>15}".format("", str(s) + ",", "", w1=width)
        lines.append(line)
    return "\n".join(lines)


def summary(
    model, input_size, batch_size=-1, device=torch.device("cuda:0"), dtypes=None
):
    result, params_info = summary_string(model, input_size, batch_size, device, dtypes)
    print(result)

    return params_info


def summary_string(
    model, input_size, batch_size=-1, device=torch.device("cuda:0"), dtypes=None
):
    if dtypes == None:
        dtypes = [torch.FloatTensor] * len(input_size)

    summary_str = ""

    def register_hook(module_name, module):
        def hook(module, input, output):
            class_name = str(module.__class__).split(".")[-1].split("'")[0]
            module_idx = len(summary)

            m_key = "%s-%i" % (class_name, module_idx + 1)
            summary[m_key] = OrderedDict()
            summary[m_key]["input_shape"] = extract_shapes(input)
            summary[m_key]["output_shape"] = extract_shapes(output)

            params = 0
            if hasattr(module, "weight") and hasattr(module.weight, "size"):
                params += torch.prod(torch.LongTensor(list(module.weight.size())))
                summary[m_key]["trainable"] = module.weight.requires_grad
            if hasattr(module, "bias") and hasattr(module.bias, "size"):
                params += torch.prod(torch.LongTensor(list(module.bias.size())))
            summary[m_key]["nb_params"] = params

        name_parts = module_name.split(".") if module_name else []
        if (
            not isinstance(module, nn.Sequential)
            and not isinstance(module, nn.ModuleList)
            and "parametrizations" not in name_parts
        ):
            hooks.append(module.register_forward_hook(hook))

    # multiple inputs to the network
    if isinstance(input_size, tuple):
        input_size = [input_size]

    # batch_size of 2 for batchnorm
    x = [
        torch.rand(2, *in_size).type(dtype).to(device=device)
        for in_size, dtype in zip(input_size, dtypes)
    ]

    # create properties
    summary = OrderedDict()
    hooks = []

    # register hook
    for module_name, module in model.named_modules():
        register_hook(module_name, module)

    # make a forward pass
    # print(x.shape)
    model(*x)

    # remove these hooks
    for h in hooks:
        h.remove()

    max_layer_len = max(len(layer) for layer in summary)

    summary_str += "-" * (max_layer_len + 43) + "\n"
    line_new = "{:>{w1}}  {:>25} {:>15}".format(
        "Layer (type)", "Output Shape", "Param #", w1=max_layer_len
    )
    summary_str += line_new + "\n"
    summary_str += "=" * (max_layer_len + 43) + "\n"
    total_params = 0
    total_output = 0
    trainable_params = 0
    for layer in summary:
        # input_shape, output_shape, trainable, nb_params
        shapes = summary[layer]["output_shape"]
        line_new = format_shapes(
            layer, shapes, summary[layer]["nb_params"], max_layer_len
        )

        total_params += summary[layer]["nb_params"]

        for shape in summary[layer]["output_shape"]:
            total_output += np.prod(shape)

        if "trainable" in summary[layer]:
            if summary[layer]["trainable"] == True:
                trainable_params += summary[layer]["nb_params"]
        summary_str += line_new + "\n"

    # assume 4 bytes/number (float on cuda).
    total_input_size = abs(
        np.prod(sum(input_size, ())) * batch_size * 4.0 / (1024**2.0)
    )
    total_output_size = abs(2.0 * total_output * 4.0 / (1024**2.0))  # x2 for gradients
    total_params_size = abs(total_params * 4.0 / (1024**2.0))
    total_size = total_params_size + total_output_size + total_input_size

    summary_str += "=" * (max_layer_len + 43) + "\n"
    summary_str += "Total params: {0:,}".format(total_params) + "\n"
    summary_str += "Trainable params: {0:,}".format(trainable_params) + "\n"
    summary_str += (
        "Non-trainable params: {0:,}".format(total_params - trainable_params) + "\n"
    )
    summary_str += "-" * (max_layer_len + 43) + "\n"
    summary_str += "Input size (MB): %0.2f" % total_input_size + "\n"
    summary_str += "Forward/backward pass size (MB): %0.2f" % total_output_size + "\n"
    summary_str += "Params size (MB): %0.2f" % total_params_size + "\n"
    summary_str += "Estimated Total Size (MB): %0.2f" % total_size + "\n"
    summary_str += "-" * (max_layer_len + 43) + "\n"
    # return summary
    return summary_str, (total_params, trainable_params)
