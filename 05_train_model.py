import argparse
import os
import torch
from torch_geometric.loader import DataLoader
from importlib import import_module

from src.gcn_model import PIGNN_NNConv, DirichletBCEnforcer
from src.trainer import train, save_validation_history, TrainerState
from src.utils import get_device, plot_displacement_component, plot_displacement_errors_from_graph, convert_graph_to_double


def main():
    parser = argparse.ArgumentParser(description="Train GNN model for FEM displacement prediction (case-aware).")
    parser.add_argument("--case-config", type=str, required=True, help="Path to case config (e.g., configs/case_radius.py)")
    parser.add_argument("--graph-dataset", type=str, help="Override graph dataset path")
    parser.add_argument("--results-dir", type=str, help="Override results directory")
    parser.add_argument("--data-root", type=str, help="Override data root for plotting")
    parser.add_argument("--batch-size", type=int, help="Override batch size")
    parser.add_argument("--learning-rate", type=float, help="Override learning rate")
    parser.add_argument("--num-epochs", type=int, help="Override number of epochs")
    args = parser.parse_args()

    cfg = import_module(args.case_config.replace("/", ".").replace("\\", ".").rstrip(".py"))

    graph_dataset = args.graph_dataset if args.graph_dataset else cfg.GRAPH_DATASET_FILE
    results_dir = os.path.abspath(args.results_dir) if args.results_dir else os.path.abspath(cfg.RESULTS_DIR)
    data_root = args.data_root if args.data_root else cfg.DATA_DIR

    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(os.path.join(results_dir, "interpolated"), exist_ok=True)

    graph_list = torch.load(graph_dataset, weights_only=False)
    graph_list = [convert_graph_to_double(g) for g in graph_list]
    batch_size = args.batch_size if args.batch_size else cfg.TRAINING["batch_size"]
    graph_loader = DataLoader(graph_list, batch_size=batch_size, shuffle=True)

    input_min = cfg.INPUT_MIN
    input_max = cfg.INPUT_MAX
    output_min = cfg.OUTPUT_MIN
    output_max = cfg.OUTPUT_MAX

    if cfg.FEATURE_TYPE in ("radius", "multi"):
        bc_x0 = DirichletBCEnforcer(axis=0, target_value=-1.0, tol=1e-5, enforced_displacement=[-1.0, -1.0])
        bc_y1 = DirichletBCEnforcer(axis=1, target_value=+1.0, tol=1e-5, enforced_displacement=[None, -1.0])
    else:
        bc_x0 = DirichletBCEnforcer(axis=0, target_value=-1.0, tol=1e-5, enforced_displacement=[-1.0, 0.0])
        bc_y1 = DirichletBCEnforcer(axis=1, target_value=0.0, tol=1e-5, enforced_displacement=[None, 0.0])

    device = get_device()

    layer_dims = [16, 16, 16, 16] if cfg.FEATURE_TYPE in ("radius", "multi") else [16, 16] # please refer to the paper for details and exact number of layers
    model = PIGNN_NNConv(
        in_channels=cfg.IN_CHANNELS,
        edge_feat_dim=3,
        layer_dims=layer_dims,
        out_channels=2,
        activation="tanh",
        input_min=input_min,
        input_max=input_max,
        output_min=output_min,
        output_max=output_max,
        bc_enforcer=[bc_x0, bc_y1]
    ).to(device).double()

    learning_rate = args.learning_rate if args.learning_rate else cfg.TRAINING["learning_rate"]
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=25)

    num_epochs = args.num_epochs if args.num_epochs else cfg.TRAINING["num_epochs"]
    state = TrainerState(log_path=os.path.join(results_dir, "u_flat_updates.txt"))

    result = None
    for epoch in range(num_epochs):
        print(f"\nEpoch {epoch + 1}/{num_epochs}")
        for graph_batch in graph_loader:
            graph_batch = graph_batch.to(device)
            result = train(
                model=model,
                data=graph_batch,
                K=graph_batch.K,
                f=graph_batch.f,
                DBC_csv=None,
                num_epochs=1,
                lr=learning_rate,
                lambda_sup=cfg.TRAINING["lambda_sup"],
                lambda_res=cfg.TRAINING["lambda_res"],
                optimizer=optimizer,
                lambda_DBC=cfg.TRAINING["lambda_dbc"],
                optimizer_type="adam",
                device=device,
                val_frequency=cfg.TRAINING["val_frequency"],
                val_num_graphs=cfg.TRAINING["val_num_graphs"],
                graph_list_path=graph_dataset,
                num_graphs_in_dataset=len(graph_list),
                scheduler=scheduler,
                state=state,
                seed=42,
            )
        if (epoch + 1) % 500 == 0:
            save_path = os.path.join(results_dir, f"model_epoch_{epoch + 1}.pt")
            checkpoint = {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
            }
            torch.save(checkpoint, save_path)
            print(f"Checkpoint saved at epoch {epoch + 1}: {save_path}")
            if result == "early_stopping":
                break
        if result == "early_stopping":
            break

    save_validation_history(state, filepath=os.path.join(results_dir, "validation_loss_history.csv"))
    final_save_path = os.path.join(results_dir, "model_final.pt")
    final_checkpoint = {
        "epoch": num_epochs,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
    }
    torch.save(final_checkpoint, final_save_path)
    print(f"Model saved to: {final_save_path}")

    graph_number = min(50, len(graph_list) - 1)
    example_graph = graph_list[graph_number].to(device)
    with torch.no_grad():
        u_pred = model(example_graph.x, example_graph.edge_index, example_graph.edge_attr)

    plot_displacement_component(u_pred, graph_number, data_root=data_root, save_dir=os.path.join(results_dir, "interpolated"))
    plot_displacement_errors_from_graph(
        u_pred=u_pred,
        graph=example_graph,
        save_dir=os.path.join(results_dir, "interpolated")
    )
    print("Batched parameterized training complete!")

    if state.log_handle:
        state.log_handle.close()


if __name__ == "__main__":
    main()
