"""Print the section 3.2 derivative, chain-rule and finite-difference checks."""

from __future__ import annotations

import argparse

import torch
from llm101.gradcheck import finite_difference, relative_error
from llm101.next_token import pair_tensors
from llm101.stage2 import ToyStack, mean_cross_entropy


def _line(label: str, value: object) -> None:
    print(f"{label:<28}{value}")


def _probe_loss(
    model: ToyStack,
    inputs: torch.Tensor,
    targets: torch.Tensor,
    delta: float,
) -> float:
    """Return the stage-2 loss after adding ``delta`` to output bias 0."""
    original = float(model.output.bias[0].item())
    model.output.bias[0] = original + delta
    loss, _ = mean_cross_entropy(model.forward(inputs), targets)
    model.output.bias[0] = original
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=int, default=2)
    args = parser.parse_args()

    if args.stage != 2:
        raise NotImplementedError(
            f"TODO 3.{args.stage}: only the stage-2 gradient checks are implemented"
        )
    print("stage 2 | derivative, chain rule and finite differences")
    _stage2_parameter_probe()
    _scalar_derivative()
    _chain_rule()
    _step_sizes()
    _tiny_linear()


if __name__ == "__main__":
    main()
