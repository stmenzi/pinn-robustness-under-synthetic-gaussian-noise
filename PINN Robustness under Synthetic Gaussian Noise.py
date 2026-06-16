import math
import csv
import torch
import numpy as np
import matplotlib.pyplot as plt

torch.set_default_dtype(torch.float64)

# -------------------------------------------------
# Settings
# -------------------------------------------------

SPIN_A = 0.7
M = 0.0
OMEGA = 0.5
LAMBDA = 2.0

NOISE_LEVELS = [0.00, 0.01, 0.03, 0.05, 0.10]

EPOCHS_REFERENCE = 10000
EPOCHS_NOISE = 10000

N_POINTS = 200
LEARNING_RATE = 1e-3

# Important weights
BETA_NORM = 10.0
BETA_DATA = 10.0

SEED = 42


# -------------------------------------------------
# PINN model
# -------------------------------------------------

class PINN(torch.nn.Module):
    def __init__(self):
        super().__init__()

        self.net = torch.nn.Sequential(
            torch.nn.Linear(1, 50),
            torch.nn.Tanh(),

            torch.nn.Linear(50, 50),
            torch.nn.Tanh(),

            torch.nn.Linear(50, 50),
            torch.nn.Tanh(),

            torch.nn.Linear(50, 50),
            torch.nn.Tanh(),

            torch.nn.Linear(50, 1)
        )

    def forward(self, theta):
        return self.net(theta)


# -------------------------------------------------
# PDE residual
# -------------------------------------------------

def pde_residual(model, theta, spin_a):
    psi = model(theta)

    dpsi = torch.autograd.grad(
        psi,
        theta,
        grad_outputs=torch.ones_like(psi),
        create_graph=True
    )[0]

    sin_theta = torch.sin(theta)
    cos_theta = torch.cos(theta)

    flux = sin_theta * dpsi

    dflux = torch.autograd.grad(
        flux,
        theta,
        grad_outputs=torch.ones_like(flux),
        create_graph=True
    )[0]

    residual = dflux + (
        LAMBDA
        - (M ** 2) / (sin_theta ** 2)
        - (SPIN_A ** 2) * (OMEGA ** 2) * (cos_theta ** 2)
    ) * psi

    return residual


# -------------------------------------------------
# Common losses
# -------------------------------------------------

def boundary_loss(model):
    psi_0 = model(torch.tensor([[0.0]]))
    psi_pi = model(torch.tensor([[math.pi]]))

    return torch.mean(psi_0 ** 2) + torch.mean(psi_pi ** 2)


def normalization_loss(model):
    """
    Prevents the trivial zero solution.
    Forces psi(pi/2) = 1.
    """
    theta_mid = torch.tensor([[math.pi / 2]])
    psi_mid = model(theta_mid)

    return torch.mean((psi_mid - 1.0) ** 2)


# -------------------------------------------------
# Train clean reference PINN
# -------------------------------------------------

def train_reference_pinn(theta):
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    model = PINN()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    for epoch in range(EPOCHS_REFERENCE):
        optimizer.zero_grad()

        residual = pde_residual(model, theta, SPIN_A)

        loss_pde = torch.mean(residual ** 2)
        loss_bc = boundary_loss(model)
        loss_norm = normalization_loss(model)

        loss_total = loss_pde + loss_bc + BETA_NORM * loss_norm

        loss_total.backward()
        optimizer.step()

        if epoch % 1000 == 0:
            print(
                f"REFERENCE epoch={epoch}, "
                f"total={loss_total.item():.3e}, "
                f"pde={loss_pde.item():.3e}, "
                f"bc={loss_bc.item():.3e}, "
                f"norm={loss_norm.item():.3e}"
            )

    return model


# -------------------------------------------------
# Train noisy PINN
# -------------------------------------------------

def train_noisy_pinn(theta, psi_ref, sigma, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = PINN()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    noise = sigma * torch.randn_like(psi_ref)
    psi_noisy = psi_ref + noise

    final_total_loss = None
    final_pde_loss = None
    final_bc_loss = None
    final_norm_loss = None
    final_data_loss = None

    for epoch in range(EPOCHS_NOISE):
        optimizer.zero_grad()

        residual = pde_residual(model, theta, SPIN_A)

        loss_pde = torch.mean(residual ** 2)
        loss_bc = boundary_loss(model)
        loss_norm = normalization_loss(model)

        psi_pred = model(theta)
        loss_data = torch.mean((psi_pred - psi_noisy) ** 2)

        loss_total = (
            loss_pde
            + loss_bc
            + BETA_NORM * loss_norm
            + BETA_DATA * loss_data
        )

        loss_total.backward()
        optimizer.step()

        final_total_loss = loss_total.item()
        final_pde_loss = loss_pde.item()
        final_bc_loss = loss_bc.item()
        final_norm_loss = loss_norm.item()
        final_data_loss = loss_data.item()

        if epoch % 1000 == 0:
            print(
                f"sigma={sigma:.2f}, epoch={epoch}, "
                f"total={final_total_loss:.3e}, "
                f"pde={final_pde_loss:.3e}, "
                f"bc={final_bc_loss:.3e}, "
                f"norm={final_norm_loss:.3e}, "
                f"data={final_data_loss:.3e}"
            )

    with torch.no_grad():
        psi_pred_final = model(theta)

        relative_error = (
            torch.linalg.norm(psi_pred_final - psi_ref)
            / torch.linalg.norm(psi_ref)
        ).item()

    return {
        "sigma": sigma,
        "total_loss": final_total_loss,
        "pde_loss": final_pde_loss,
        "bc_loss": final_bc_loss,
        "norm_loss": final_norm_loss,
        "data_loss": final_data_loss,
        "relative_error": relative_error
    }


# -------------------------------------------------
# Main
# -------------------------------------------------

def main():
    eps = 1e-3

    theta = torch.linspace(eps, math.pi - eps, N_POINTS).reshape(-1, 1)
    theta.requires_grad_(True)

    print("\n========================================")
    print("Training clean reference PINN")
    print("========================================")

    reference_model = train_reference_pinn(theta)

    with torch.no_grad():
        psi_ref = reference_model(theta).detach()

    results = []

    for index, sigma in enumerate(NOISE_LEVELS):
        print("\n========================================")
        print(f"Training noisy PINN for sigma = {sigma}")
        print("========================================")

        result = train_noisy_pinn(
            theta=theta,
            psi_ref=psi_ref,
            sigma=sigma,
            seed=SEED + 100 + index
        )

        results.append(result)

    # Save CSV
    with open("noise_robustness_results.csv", "w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "sigma",
                "total_loss",
                "pde_loss",
                "bc_loss",
                "norm_loss",
                "data_loss",
                "relative_error"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n\nLaTeX table rows:")
    print("----------------------------------------")

    for r in results:
        sigma = r["sigma"]
        err = r["relative_error"]

        if sigma == 0.00:
            interpretation = "Noise-free baseline"
        elif sigma <= 0.03:
            interpretation = "Stable low-noise regime"
        elif sigma <= 0.05:
            interpretation = "Moderate-noise degradation"
        else:
            interpretation = "Strong-noise degradation"

        print(f"{sigma:.2f} & {err:.4f} & {interpretation} \\\\")

    # Plot
    noise_values = [r["sigma"] for r in results]
    error_values = [r["relative_error"] for r in results]

    plt.figure(figsize=(7, 4.5))

    plt.plot(
        noise_values,
        error_values,
        marker="o",
        linewidth=2
    )

    plt.xlabel("Gaussian noise level σ")
    plt.ylabel("Relative reconstruction error")
    plt.title("PINN Robustness under Synthetic Gaussian Noise")

    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    plt.savefig("pinn_noise_robustness.png", dpi=300)
    plt.show()

    print("\nSaved files:")
    print("noise_robustness_results.csv")
    print("pinn_noise_robustness.png")


if __name__ == "__main__":
    main()