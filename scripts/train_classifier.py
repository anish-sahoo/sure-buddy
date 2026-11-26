"""Fine-tune the contradiction classifier. Not written yet.

Output conventions to follow (see surebuddy/reporting/run.py):

    run = Run("train_classifier", name="deberta_scifact")
    for epoch in range(epochs):
        ...
        run.log(epoch=epoch, train_loss=..., val_loss=..., val_ndcg=...)
        run.plot_history()                 # refreshes plots/history.png every epoch
    run.save_json("metrics", {...})

Use surebuddy.config.resolve_device() for the device. Train only on data that isn't one of
our test queries (Query.split == "test").
"""


def main() -> None:
    raise NotImplementedError("classifier training isn't written yet")


if __name__ == "__main__":
    main()
