"""MLflow adapter for the verified antifraud inference implementation."""
import mlflow


class MLflowFraudEnsemble(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        # The model bundle contains the core implementation and all three files.
        from ensemble import FraudEnsemble
        self.ensemble = FraudEnsemble(
            context.artifacts["config"], context.artifacts["lightgbm"], context.artifacts["catboost"]
        )

    def predict(self, context, model_input, params=None):
        return self.ensemble.predict(model_input)


# Models-from-code stores source code rather than pickling the live models.
mlflow.models.set_model(MLflowFraudEnsemble())
