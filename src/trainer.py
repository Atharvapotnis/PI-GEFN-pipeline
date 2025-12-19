import os
import random
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from src.residual_loss import compute_dirichlet_loss, compute_residual_loss, compute_supervised_loss
from src.utils import convert_graph_to_double


def set_seed(seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


set_seed(42)


def relative_error(a, b):
    return torch.norm(a - b, p=2) / torch.norm(b, p=2)


@dataclass
class TrainerState:
    val_graphs: Optional[List[torch.Tensor]] = None
    best_val_loss: float = float("inf")
    patience_counter: int = 0
    subepoch_counter: int = 0
    dataset_epoch_counter: int = 0
    validation_loss_history: List[Tuple[int, float, float, float, float]] = field(default_factory=list)
    log_path: Optional[str] = None
    log_handle: Optional[object] = None


def compute_combined_validation_error(model, val_graphs, device):
    model.eval()
    errors = []
    u_pred_list = []
    u_true_list = []

    with torch.no_grad():
        for graph in val_graphs:
            graph = graph.to(device)
            u_pred = model(graph.x, graph.edge_index, graph.edge_attr)
            val_indices = graph.validation_nodes.to(device)
            val_dofs = graph.validation_dofs.to(device)
            val_values = graph.u_true_validation.to(device)
            val_pred = u_pred[val_indices, val_dofs]

            u_pred_list.append(val_pred.view(-1))
            u_true_list.append(val_values.view(-1))

            err = relative_error(val_pred, val_values).item()
            errors.append(err)

    mean_err = np.mean(errors)
    median_err = np.median(errors)
    max_err = np.max(errors)

    u_pred_all = torch.cat(u_pred_list, dim=0)
    u_true_all = torch.cat(u_true_list, dim=0)
    global_err = relative_error(u_pred_all, u_true_all).item()

    print(f"Validation errors - mean: {mean_err:.3e}, median: {median_err:.3e}, max: {max_err:.3e}, global: {global_err:.3e}")
    return mean_err, median_err, max_err


def init_validation_graphs(graph_list_path, val_num_graphs, seed=42):
    rng = np.random.default_rng(seed)
    graph_list = torch.load(graph_list_path, weights_only=False)
    total = len(graph_list)
    if total == 0:
        raise ValueError("Graph list is empty; cannot select validation graphs.")
    val_count = min(val_num_graphs, total)
    if val_count < val_num_graphs:
        print(f"Requested {val_num_graphs} validation graphs, but only {total} available. Using {val_count}.")
    val_indices = rng.choice(total, val_count, replace=False)
    return [convert_graph_to_double(graph_list[i]) for i in val_indices]


def train(
    model,
    data,
    K,
    f,
    state: TrainerState,
    DBC_csv=None,
    num_epochs=1,
    lr=1e-3,
    patience=50,
    min_delta=1e-6,
    optimizer_type="adam",
    lambda_sup=1e13,
    lambda_res=1e-7,
    lambda_DBC=0,
    val_frequency=50,
    val_num_graphs=50,
    graph_list_path="parameterized_2d_plate_with_hole_dogbone_material_param/graph_dataset_train.pt",
    num_graphs_in_dataset=100,
    device="cpu",
    optimizer=None,
    scheduler=None,
    seed=42,
):
    if state.val_graphs is None:
        state.val_graphs = init_validation_graphs(graph_list_path, val_num_graphs, seed=seed)
        print(f"Validation set of {val_num_graphs} graphs selected (seeded)")
        if state.log_path:
            state.log_handle = open(state.log_path, "w")

    model.train()

    if optimizer is None:
        if optimizer_type == "adam":
            optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        elif optimizer_type == "lbfgs":
            optimizer = torch.optim.LBFGS(model.parameters(), lr=lr, max_iter=20, history_size=100)
        else:
            raise ValueError("Unsupported optimizer type")

    for _ in range(num_epochs):
        optimizer.zero_grad()

        u_pred = model(data.x, data.edge_index, data.edge_attr).double()
        K = K.double()
        f = f.double()
        u_flat = u_pred.view(-1, 1)

        if hasattr(data, "u_true_supervised") and data.u_true_supervised is not None:
            u_supervised = data.u_true_supervised.to(device).view(-1, 1).double()
            supervised_nodes = data.supervised_nodes.to(device)
            supervised_dofs = data.supervised_dofs.to(device)
            dof_indices = 2 * supervised_nodes + supervised_dofs
            u_pred_supervised = u_flat[dof_indices]
            loss_sup = compute_supervised_loss(u_pred_supervised, u_supervised)
        else:
            loss_sup = 0

        loss_res = compute_residual_loss(K, f, u_pred)
        loss_DBC = 0

        loss = lambda_sup * loss_sup + lambda_res * loss_res + lambda_DBC * loss_DBC
        loss.backward()
        optimizer.step()

        if state.subepoch_counter % 100 == 0 and state.log_handle:
            u_np = u_flat.detach().cpu().numpy().flatten()
            state.log_handle.write(f"Subepoch {state.subepoch_counter}\n")
            state.log_handle.write(" ".join([f"{val:.6e}" for val in u_np]) + "\n\n")

        state.subepoch_counter += 1

        if state.subepoch_counter % num_graphs_in_dataset == 0:
            state.dataset_epoch_counter += 1
            print(f"Completed dataset epoch {state.dataset_epoch_counter}")

            if state.dataset_epoch_counter % val_frequency == 0:
                mean_err, median_err, max_err = compute_combined_validation_error(model, state.val_graphs, device)
                current_lr = optimizer.param_groups[0]["lr"]

                state.validation_loss_history.append(
                    (
                        state.dataset_epoch_counter,
                        mean_err,
                        median_err,
                        max_err,
                        current_lr,
                    )
                )

                if scheduler is not None:
                    scheduler.step(mean_err)

                if mean_err < state.best_val_loss - min_delta:
                    state.best_val_loss = mean_err
                    state.patience_counter = 0
                    save_path = "parameterized_2d_plate_with_hole_dogbone_material_param/results/best_model_same_mesh_feature_less.pt"
                    checkpoint = {
                        "epoch": state.dataset_epoch_counter + 1,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                    }
                    torch.save(checkpoint, save_path)
                    print(f"New best model saved at dataset epoch {state.dataset_epoch_counter}")
                else:
                    state.patience_counter += 1
                    print(f"Patience: {state.patience_counter}/{patience}")

                if state.patience_counter >= patience:
                    print(f"Early stopping at dataset epoch {state.dataset_epoch_counter}")
                    if state.log_handle:
                        state.log_handle.close()
                    return "early_stopping"

        if state.subepoch_counter % 5 == 0:
            print(
                f"Subepoch {state.subepoch_counter:05d} | Loss: {loss.item():.4e} | "
                f"Sup: {loss_sup:.4e} | Res: {loss_res:.4e} | DBC: {loss_DBC:.4e}"
            )


def save_validation_history(state: TrainerState, filepath="parameterized_2d_plate_with_hole_dogbone_material_param/results/validation_loss_history.csv"):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    df = pd.DataFrame(
        state.validation_loss_history,
        columns=["dataset_epoch", "mean_rel_error", "median_rel_error", "max_rel_error", "learning_rate"],
    )
    df.to_csv(filepath, index=False)
    print(f"Saved validation loss history to {filepath}")
