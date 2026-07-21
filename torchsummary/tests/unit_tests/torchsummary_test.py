import unittest

import torch
import torch.nn.utils.parametrize as parametrize

from torchsummary import summary, summary_string
from torchsummary.tests.test_models.test_model import (
    MultipleInputNet,
    MultipleInputNetDifferentDtypes,
    SingleInputNet,
)

gpu_if_available = "cuda:0" if torch.cuda.is_available() else "cpu"


class torchsummaryTests(unittest.TestCase):
    def test_single_input(self):
        model = SingleInputNet()
        input = (1, 28, 28)
        total_params, trainable_params = summary(model, input, device="cpu")
        self.assertEqual(total_params, 21840)
        self.assertEqual(trainable_params, 21840)

    def test_multiple_input(self):
        model = MultipleInputNet()
        input1 = (1, 300)
        input2 = (1, 300)
        total_params, trainable_params = summary(model, [input1, input2], device="cpu")
        self.assertEqual(total_params, 31120)
        self.assertEqual(trainable_params, 31120)

    def test_single_layer_network(self):
        model = torch.nn.Linear(2, 5)
        input = (1, 2)
        total_params, trainable_params = summary(model, input, device="cpu")
        self.assertEqual(total_params, 15)
        self.assertEqual(trainable_params, 15)

    def test_single_layer_network_on_gpu(self):
        model = torch.nn.Linear(2, 5)
        if torch.cuda.is_available():
            model.cuda()
        input = (1, 2)
        total_params, trainable_params = summary(model, input, device=gpu_if_available)
        self.assertEqual(total_params, 15)
        self.assertEqual(trainable_params, 15)

    def test_multiple_input_types(self):
        model = MultipleInputNetDifferentDtypes()
        input1 = (1, 300)
        input2 = (1, 300)
        dtypes = [torch.FloatTensor, torch.LongTensor]
        total_params, trainable_params = summary(
            model, [input1, input2], device="cpu", dtypes=dtypes
        )
        self.assertEqual(total_params, 31120)
        self.assertEqual(trainable_params, 31120)


class torchsummarystringTests(unittest.TestCase):
    def test_single_input(self):
        model = SingleInputNet()
        input = (1, 28, 28)
        result, (total_params, trainable_params) = summary_string(
            model, input, device="cpu"
        )
        self.assertEqual(type(result), str)
        self.assertEqual(total_params, 21840)
        self.assertEqual(trainable_params, 21840)

    def test_frozen_bias_accounting(self):
        model = torch.nn.Linear(2, 5)
        model.bias.requires_grad = False
        _, (total_params, trainable_params) = summary_string(
            model, (1, 2), device="cpu"
        )
        self.assertEqual(total_params, 15)
        self.assertEqual(trainable_params, 10)

    def test_non_weight_parameter_is_counted(self):
        class ModelWithExtraParameter(torch.nn.Module):
            def __init__(self):
                super(ModelWithExtraParameter, self).__init__()
                self.linear = torch.nn.Linear(2, 2, bias=False)
                self.extra = torch.nn.Parameter(torch.ones(3))

            def forward(self, x):
                return self.linear(x) * self.extra[:2]

        model = ModelWithExtraParameter()
        _, (total_params, trainable_params) = summary_string(
            model, (1, 2), device="cpu"
        )
        self.assertEqual(total_params, 7)
        self.assertEqual(trainable_params, 7)

    def test_parametrization_submodules_are_filtered(self):
        class IdentityParametrization(torch.nn.Module):
            def forward(self, x):
                return x

        model = torch.nn.Linear(2, 2)
        parametrize.register_parametrization(model, "weight", IdentityParametrization())
        result, (total_params, trainable_params) = summary_string(
            model, (1, 2), device="cpu"
        )

        self.assertEqual(total_params, 6)
        self.assertEqual(trainable_params, 6)
        self.assertNotIn("IdentityParametrization", result)
        self.assertNotIn("Displayed (effective) params", result)
        self.assertNotIn("Buffer params", result)

    def test_parametrization_owned_parameters_are_counted_on_parent_layer(self):
        class ParametrizationWithAuxParameter(torch.nn.Module):
            def __init__(self):
                super(ParametrizationWithAuxParameter, self).__init__()
                self.aux = torch.nn.Parameter(torch.ones(3), requires_grad=False)

            def forward(self, x):
                return x

        model = torch.nn.Linear(2, 2)
        parametrize.register_parametrization(
            model, "weight", ParametrizationWithAuxParameter()
        )
        result, (total_params, trainable_params) = summary_string(
            model, (1, 2), device="cpu"
        )

        self.assertEqual(total_params, 9)
        self.assertEqual(trainable_params, 6)
        param_line = next(
            line for line in result.splitlines() if "ParametrizedLinear-1" in line
        )
        self.assertTrue(param_line.rstrip().endswith("9"))


if __name__ == "__main__":
    unittest.main(buffer=True)
