"""Print the section 3.2-3.4 gradient and Parameter checks."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from llm101.gradcheck import finite_difference, relative_error
from llm101.layers import GELU, Embedding, LayerNorm, Linear
from llm101.losses import softmax, softmax_cross_entropy
from llm101.model import GPTConfig, TinyGPT
from llm101.next_token import pair_tensors
from llm101.parameters import Parameter
from llm101.stage2 import ToyStack, load_checkpoint, mean_cross_entropy


def _line(label: str, value: object) -> None:
    print(f"{label:<32}{value}")


def _probe_loss(
    model: ToyStack,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    delta: float,
) -> float:
    """Return the stage-2 loss after adding ``delta`` to output bias 0."""
    bias = model.output.bias
    original = float(bias.value[0].item())
    bias.value[0] = original + delta
    loss, _ = mean_cross_entropy(model.forward(inputs), targets)
    bias.value[0] = original
    return float(loss.item())


def _stage2_parameter_probe() -> None:
    print("\nstage 2 parameter probe: output bias 0")
    model = ToyStack(seed=7)
    inputs, targets = pair_tensors()
    minus = _probe_loss(model, inputs, targets, -0.1)
    base = _probe_loss(model, inputs, targets, 0.0)
    plus = _probe_loss(model, inputs, targets, 0.1)
    numerical = (plus - minus) / 0.2
    _, grad_logits = mean_cross_entropy(model.forward(inputs), targets)
    analytic = float(grad_logits.sum(dim=0)[0].item())
    _line("b0 -0.1 / 0 / +0.1", f"{minus:.9f} / {base:.9f} / {plus:.9f}")
    _line("central slope", f"{numerical:.9f}")
    _line("analytic db0", f"{analytic:.9f}")


def _scalar_derivative() -> None:
    print("scalar derivative")
    _line("f(w)=3w^2+2w-1 at w=1", "f'(1)=8")
    _line("f(x,y)=x^2*y+y at (2,3)", "df/dx=12, df/dy=5")
    point = torch.tensor([1.0, 2.0], dtype=torch.float64)
    gradient = torch.tensor([2.0, 12.0], dtype=torch.float64)
    step = torch.tensor([0.1, 0.1], dtype=torch.float64)
    start = float((point[0].square() + 3.0 * point[1].square()).item())
    moved = point - step * gradient
    end = float((moved[0].square() + 3.0 * moved[1].square()).item())
    _line("L(w1,w2)=w1^2+3w2^2", f"gradient={gradient.tolist()}")
    _line("one small step", f"{point.tolist()} -> {moved.tolist()}")
    _line("L before/after", f"{start:.4f} -> {end:.4f}")


def _chain_rule() -> None:
    print("\nchain rule")
    x = torch.tensor(1.0, dtype=torch.float64)
    numerical = finite_difference(x, lambda: (2.0 * x + 1.0) ** 2, h=1e-6)
    analytic = torch.tensor(12.0, dtype=torch.float64)
    _line("L=(2x+1)^2, x=1", "dL/dx=4(2x+1)=12")
    _line("finite difference h=1e-6", f"{float(numerical.item()):.12f}")
    _line("relative error", f"{float(relative_error(analytic, numerical)):.3e}")


def _step_sizes() -> None:
    print("\nstep size on f(x)=x^3 at x=1")
    for h in (1e-2, 1e-6, 1e-9):
        x = torch.tensor(1.0, dtype=torch.float64)
        numerical = finite_difference(x, lambda x=x: x**3, h=h)
        error = abs(float(numerical.item()) - 3.0)
        _line(
            f"h={h:g}", f"derivative={float(numerical.item()):.12f} error={error:.3e}"
        )


def _linear_backward_check() -> None:
    """Run the layer backward on the fixed 2x2-by-2x3 example."""
    print("\nLinear backward: X(2,2) W(2,3) b(3)")
    x = torch.tensor([[0.2, -0.4], [0.7, 0.3]], dtype=torch.float64)
    weight = torch.tensor([[0.1, -0.2, 0.3], [0.4, 0.5, -0.6]], dtype=torch.float64)
    bias = torch.tensor([0.01, -0.02, 0.03], dtype=torch.float64)
    grad_output = torch.tensor(
        [[0.1, -0.2, 0.5], [0.4, 0.3, -0.1]], dtype=torch.float64
    )
    linear = Linear(2, 3, dtype=torch.float64)
    linear.weight.value = weight.clone()
    linear.bias.value = bias.clone()
    linear.forward(x)
    grad_input = linear.backward(grad_output)

    def projected_loss() -> torch.Tensor:
        return (linear.forward(x) * grad_output).sum()

    numerical_weight = finite_difference(linear.weight.value, projected_loss)
    numerical_bias = finite_difference(linear.bias.value, projected_loss)
    numerical_input = finite_difference(x, projected_loss)
    _line(
        "dW[0,1] analytic/numeric",
        f"{linear.weight.grad[0, 1].item():.12f} / {numerical_weight[0, 1].item():.12f}",
    )
    _line(
        "db[1] analytic/numeric",
        f"{linear.bias.grad[1].item():.12f} / {numerical_bias[1].item():.12f}",
    )
    _line(
        "dX[0,0] analytic/numeric",
        f"{grad_input[0, 0].item():.12f} / {numerical_input[0, 0].item():.12f}",
    )
    for name, analytic, numeric in (
        ("dW", linear.weight.grad, numerical_weight),
        ("db", linear.bias.grad, numerical_bias),
        ("dX", grad_input, numerical_input),
    ):
        _line(
            f"max relative error {name}",
            f"{float(relative_error(analytic, numeric).max().item()):.3e}",
        )


def _embedding_backward_check() -> None:
    """Show scatter-add for ids [1, 2, 1] and check it numerically."""
    print("\nEmbedding backward: ids [1, 2, 1]")
    embedding = Embedding(
        5,
        2,
        generator=torch.Generator().manual_seed(1),
        dtype=torch.float64,
    )
    indices = torch.tensor([1, 2, 1], dtype=torch.long)
    grad_output = torch.tensor(
        [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]], dtype=torch.float64
    )
    embedding.forward(indices)
    embedding.backward(grad_output)
    _line("grad row 1", embedding.weight.grad[1].tolist())
    _line("grad row 2", embedding.weight.grad[2].tolist())
    _line("zero rows", torch.count_nonzero(embedding.weight.grad[[0, 3, 4]]).item())

    def projected_loss() -> torch.Tensor:
        return (embedding.forward(indices) * grad_output).sum()

    numerical = finite_difference(embedding.weight.value, projected_loss)
    _line(
        "max relative error",
        f"{float(relative_error(embedding.weight.grad, numerical).max().item()):.3e}",
    )


def _stage4_counts() -> None:
    print("\nstage 4 parameters")
    model = ToyStack(seed=7)
    total, stage2_trainable = model.parameter_counts()
    _line("total", f"{total:,}")
    _line("stage 2/3 trainable", f"{stage2_trainable:,}")
    _line("stage 4 trainable", f"{total:,}")


def _layer_norm_check() -> None:
    """Show the LayerNorm correction terms and their finite-difference check."""
    print("\nLayerNorm backward: x(1,3), gain [2,1,0.5], bias [0.1,-0.2,0.3]")
    x = torch.tensor([[0.2, -0.4, 0.7]], dtype=torch.float64)
    layer = LayerNorm(3, dtype=torch.float64)
    layer.gain.value = torch.tensor([2.0, 1.0, 0.5], dtype=torch.float64)
    layer.bias.value = torch.tensor([0.1, -0.2, 0.3], dtype=torch.float64)
    grad_output = torch.tensor([[0.4, -0.2, 0.3]], dtype=torch.float64)
    layer.forward(x)
    grad_input = layer.backward(grad_output)
    _line("dX", grad_input.tolist())
    _line("dgain", layer.gain.grad.tolist())
    _line("dbias", layer.bias.grad.tolist())
    _line("sum(dX)", f"{float(grad_input.sum().item()):.3e}")

    def projected_loss() -> torch.Tensor:
        return (layer.forward(x) * grad_output).sum()

    numerical_input = finite_difference(x, projected_loss)
    numerical_gain = finite_difference(layer.gain.value, projected_loss)
    numerical_bias = finite_difference(layer.bias.value, projected_loss)
    for name, analytic, numeric in (
        ("dX", grad_input, numerical_input),
        ("dgain", layer.gain.grad, numerical_gain),
        ("dbias", layer.bias.grad, numerical_bias),
    ):
        _line(
            f"max relative error {name}",
            f"{float(relative_error(analytic, numeric).max().item()):.3e}",
        )

    inverse_std = torch.rsqrt(x.var(dim=-1, unbiased=False, keepdim=True) + layer.eps)
    naive = grad_output * layer.gain.value * inverse_std
    _line("naive dX", naive.tolist())
    _line("naive sum(dX)", f"{float(naive.sum().item()):.6f}")
    _line(
        "naive max relative error",
        f"{float(relative_error(naive, numerical_input).max().item()):.3e}",
    )
    x_hat = (x - x.mean(dim=-1, keepdim=True)) * inverse_std
    _line("naive dot x_hat", f"{float((naive * x_hat).sum().item()):.6f}")
    _line("true dot x_hat", f"{float((grad_input * x_hat).sum().item()):.3e}")

    constant = LayerNorm(4, dtype=torch.float64)
    constant.forward(torch.ones(2, 4, dtype=torch.float64))
    constant_grad = constant.backward(torch.ones(2, 4, dtype=torch.float64))
    _line("constant dX finite", bool(torch.isfinite(constant_grad).all()))
    _line("constant dX", constant_grad.tolist())


def _stage5_counts() -> None:
    print("\nstage 5 parameters")
    model = ToyStack(seed=7, use_layer_norm=True)
    total = sum(parameter.numel() for parameter in model.parameters())
    _line("total", f"{total:,}")
    _line("LayerNorm gain+bias", "32")


def _gelu_check() -> None:
    """Compare tanh GELU with the exact erf form and check its derivative."""
    print("\nGELU: exact erf vs tanh approximation")
    points = torch.tensor([-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0], dtype=torch.float64)
    exact = GELU().forward(points)
    tanh = (
        0.5
        * points
        * (
            1.0
            + torch.tanh(math.sqrt(2.0 / math.pi) * (points + 0.044715 * points.pow(3)))
        )
    )
    differences = (exact - tanh).abs()
    _line("max |exact - tanh|", f"{float(differences.max().item()):.6e}")
    _line("at x=0 exact/tanh", f"{exact[3].item():.6f} / {tanh[3].item():.6f}")
    _line("at x=1 exact/tanh", f"{exact[4].item():.6f} / {tanh[4].item():.6f}")
    _line("at x=-1 exact/tanh", f"{exact[2].item():.6f} / {tanh[2].item():.6f}")

    gelu = GELU()
    x = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64)
    grad_output = torch.ones_like(x)
    gelu.forward(x)
    derivative = gelu.backward(grad_output)
    _line("derivative at -1/0/1", [round(value, 6) for value in derivative.tolist()])
    numerical = finite_difference(x, lambda: gelu.forward(x).sum())
    _line("finite difference", [round(value, 6) for value in numerical.tolist()])
    _line(
        "max relative error GELU",
        f"{float(relative_error(derivative, numerical).max().item()):.3e}",
    )

    golden_path = (
        Path(__file__).resolve().parents[1] / "tests" / "data" / "ch01-logits.json"
    )
    golden = json.loads(golden_path.read_text(encoding="utf-8"))
    model = TinyGPT(
        GPTConfig(**golden["config"]),
        generator=torch.Generator().manual_seed(golden["seed"]),
    )
    logits = model.forward(torch.tensor([golden["ids"]], dtype=torch.long))
    difference = (logits - torch.tensor(golden["logits"])).abs().max()
    _line("max |logits - golden|", f"{float(difference.item()):.3e}")


def _stage6_counts() -> None:
    print("\nstage 6 parameters")
    model = ToyStack(seed=7, use_layer_norm=True, use_gelu=True)
    total = sum(parameter.numel() for parameter in model.parameters())
    _line("total", f"{total:,}")
    _line("GELU parameters", "0")


def _sequence_report(model: ToyStack, ids: list[int], label: str) -> None:
    """Print per-position CE, mean CE and PPL for one fixed sequence."""
    input_ids = torch.tensor([ids[:-1]], dtype=torch.long)
    targets = torch.tensor([ids[1:]], dtype=torch.long)
    logits = model.forward_sequence(input_ids)
    probabilities = softmax(logits).reshape(-1, logits.shape[-1])
    target_probabilities = probabilities.gather(
        1, targets.reshape(-1)[:, None]
    ).squeeze(1)
    per_position = -torch.log(target_probabilities)
    loss, _ = softmax_cross_entropy(logits, targets)
    _line(f"{label} per-position", [round(float(value), 6) for value in per_position])
    _line(
        f"{label} mean/PPL",
        f"{float(loss.item()):.6f} / {float(torch.exp(loss).item()):.6f}",
    )


def _stage7_report() -> None:
    checkpoint = (
        Path(__file__).resolve().parents[1] / "artifacts" / "stages" / "stage7.pt"
    )
    if checkpoint.exists():
        model, _ = load_checkpoint(
            checkpoint,
            expected_stage=7,
            use_layer_norm=True,
            use_gelu=True,
        )
    else:
        model = ToyStack(seed=7, use_layer_norm=True, use_gelu=True)
    print("\nnext-token shift (stable softmax cross entropy)")
    _sequence_report(model, [1, 366, 185, 186, 21, 2], "English")
    _sequence_report(model, [1, 365, 184, 207, 2], "Chinese")


def _tiny_linear() -> None:
    print("\ntiny Linear: X(2,2) W(2,3) b(3)")
    x = torch.tensor([[0.2, -0.4], [0.7, 0.3]], dtype=torch.float64)
    weight = torch.tensor([[0.1, -0.2, 0.3], [0.4, 0.5, -0.6]], dtype=torch.float64)
    bias = torch.tensor([0.01, -0.02, 0.03], dtype=torch.float64)
    grad_output = torch.tensor(
        [[0.1, -0.2, 0.5], [0.4, 0.3, -0.1]], dtype=torch.float64
    )

    def projected_loss() -> torch.Tensor:
        return ((x @ weight + bias) * grad_output).sum()

    numeric_weight = finite_difference(weight, projected_loss)
    numeric_bias = finite_difference(bias, projected_loss)
    numeric_input = finite_difference(x, projected_loss)
    analytic_weight = x.T @ grad_output
    analytic_bias = grad_output.sum(dim=0)
    analytic_input = grad_output @ weight.T
    _line("dW analytic", f"{analytic_weight[0, 1].item():.6f} at [0,1]")
    _line("dW numeric", f"{numeric_weight[0, 1].item():.6f} at [0,1]")
    _line("db analytic", f"{analytic_bias.tolist()}")
    _line("dX analytic", f"{analytic_input[0, 0].item():.6f} at [0,0]")
    for name, analytic, numeric in (
        ("dW", analytic_weight, numeric_weight),
        ("db", analytic_bias, numeric_bias),
        ("dX", analytic_input, numeric_input),
    ):
        maximum = float(relative_error(analytic, numeric).max().item())
        _line(f"max relative error {name}", f"{maximum:.3e}")


def _parameter_lifecycle() -> None:
    print("\nParameter lifecycle")
    parameter = Parameter(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
    _line("value", parameter.value.tolist())
    _line("grad after construction", parameter.grad.tolist())
    parameter.grad += torch.tensor([[1.0, 0.0], [0.0, 2.0]])
    parameter.grad += torch.tensor([[0.0, 3.0], [4.0, 0.0]])
    _line("grad after two additions", parameter.grad.tolist())
    reference = parameter.grad
    parameter.zero_grad()
    _line("zero_grad keeps object", parameter.grad is reference)
    _line("grad after zero_grad", parameter.grad.tolist())
    _line("numel", parameter.numel())


def _migration_check() -> None:
    print("\nmigrated layers keep their forward values")
    x = torch.tensor([[0.2, -0.4], [0.7, 0.3]], dtype=torch.float64)
    linear = Linear(
        2, 3, generator=torch.Generator().manual_seed(3), dtype=torch.float64
    )
    raw_linear = x @ linear.weight.value + linear.bias.value
    layer_linear = linear.forward(x)
    _line(
        "Linear max abs difference",
        f"{float((raw_linear - layer_linear).abs().max().item()):.3e}",
    )

    ids = torch.tensor([1, 2, 1], dtype=torch.long)
    embedding = Embedding(5, 4, generator=torch.Generator().manual_seed(4))
    raw_embedding = embedding.weight.value[ids]
    layer_embedding = embedding.forward(ids)
    _line(
        "Embedding max abs difference",
        f"{float((raw_embedding - layer_embedding).abs().max().item()):.3e}",
    )

    norm_x = torch.tensor([[0.2, -0.4, 0.7, 0.3], [1.1, 0.0, -0.2, 0.5]])
    norm = LayerNorm(4)
    raw_norm = (norm_x - norm_x.mean(dim=-1, keepdim=True)) / torch.sqrt(
        norm_x.var(dim=-1, unbiased=False, keepdim=True) + norm.eps
    )
    raw_norm = raw_norm * norm.gain.value + norm.bias.value
    layer_norm = norm.forward(norm_x)
    _line(
        "LayerNorm max abs difference",
        f"{float((raw_norm - layer_norm).abs().max().item()):.3e}",
    )


def _parameter_counts() -> None:
    print("\nparameter counts after migration")
    small = GPTConfig(
        vocab_size=68,
        d_model=16,
        n_layers=2,
        n_heads=2,
        d_ff=32,
        max_seq_len=16,
    )
    full = GPTConfig(
        vocab_size=512,
        d_model=16,
        n_layers=2,
        n_heads=2,
        d_ff=32,
        max_seq_len=16,
    )
    for name, config in (("TinyGPT vocab 68", small), ("TinyGPT vocab 512", full)):
        model = TinyGPT(config, generator=torch.Generator().manual_seed(7))
        _line(name, f"{sum(parameter.numel() for parameter in model.parameters()):,}")
    toy = ToyStack(seed=7)
    toy_parameters = (
        *toy.embedding.parameters(),
        *toy.hidden.parameters(),
        *toy.output.parameters(),
    )
    _line("toy stack", f"{sum(parameter.numel() for parameter in toy_parameters):,}")


def _toy_stack_check() -> None:
    """Check sampled full-stack gradients in float64."""
    print("\nfull toy stack: sampled gradients (float64)")
    model = ToyStack(
        seed=7,
        use_layer_norm=True,
        use_gelu=True,
        dtype=torch.float64,
    )
    inputs, targets = pair_tensors()

    def loss_value() -> torch.Tensor:
        loss, _ = softmax_cross_entropy(model.forward(inputs), targets)
        return loss

    for parameter in model.parameters():
        parameter.zero_grad()
    _, grad_logits = softmax_cross_entropy(model.forward(inputs), targets)
    grad_hidden = model.output.backward(grad_logits)
    assert model.gelu is not None
    grad_hidden = model.gelu.backward(grad_hidden)
    grad_embedded = model.hidden.backward(grad_hidden)
    assert model.norm is not None
    grad_embedded = model.norm.backward(grad_embedded)
    model.embedding.backward(grad_embedded)

    samples = (
        (
            "embedding[366,0]",
            model.embedding.weight,
            366 * model.embedding.embedding_dim,
        ),
        ("norm gain[0]", model.norm.gain, 0),
        ("norm bias[0]", model.norm.bias, 0),
        ("hidden weight[0,0]", model.hidden.weight, 0),
        ("hidden bias[0]", model.hidden.bias, 0),
        ("output weight[0,0]", model.output.weight, 0),
        ("output bias[0]", model.output.bias, 0),
    )
    errors: list[float] = []
    for label, parameter, index in samples:
        element = parameter.value.reshape(-1)[index : index + 1]
        numerical = finite_difference(element, loss_value)
        analytical = parameter.grad.reshape(-1)[index : index + 1]
        error = float(relative_error(analytical, numerical).max().item())
        errors.append(error)
        _line(
            label,
            f"analytic {float(analytical.item()):.9f} numeric "
            f"{float(numerical.item()):.9f} rel {error:.3e}",
        )
    _line("max relative error", f"{max(errors):.3e}")


def _stage8_report() -> None:
    print("\nstage 8: final 400-step stable-CE training")
    checkpoint = (
        Path(__file__).resolve().parents[1] / "artifacts" / "stages" / "stage8.pt"
    )
    if checkpoint.exists():
        model, metadata = load_checkpoint(
            checkpoint,
            expected_stage=8,
            use_layer_norm=True,
            use_gelu=True,
        )
        _line("checkpoint step", metadata["step"])
    else:
        model = ToyStack(seed=7, use_layer_norm=True, use_gelu=True)
    _line("total parameters", f"{sum(p.numel() for p in model.parameters()):,}")
    _sequence_report(model, [1, 366, 185, 186, 21, 2], "English")
    _sequence_report(model, [1, 365, 184, 207, 2], "Chinese")
    _toy_stack_check()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, default=2)
    args = parser.parse_args()

    if args.stage == 2:
        print("stage 2 | derivative, chain rule and finite differences")
        _stage2_parameter_probe()
        _scalar_derivative()
        _chain_rule()
        _step_sizes()
        _tiny_linear()
    elif args.stage == 3:
        print("stage 3 | Parameter: value, grad and zero_grad")
        _parameter_lifecycle()
        _migration_check()
        _parameter_counts()
    elif args.stage == 4:
        print("stage 4 | Linear and Embedding backward")
        _linear_backward_check()
        _embedding_backward_check()
        _stage4_counts()
    elif args.stage == 5:
        print("stage 5 | LayerNorm backward")
        _layer_norm_check()
        _stage5_counts()
    elif args.stage == 6:
        print("stage 6 | GELU: exact erf form")
        _gelu_check()
        _stage6_counts()
    elif args.stage == 7:
        print("stage 7 | stable softmax cross entropy and next-token targets")
        _stage7_report()
    elif args.stage == 8:
        print("stage 8 | final training and full-stack gradient check")
        _stage8_report()
    else:
        raise NotImplementedError(
            f"unsupported stage {args.stage}; implemented stages are 2-8"
        )


if __name__ == "__main__":
    main()
