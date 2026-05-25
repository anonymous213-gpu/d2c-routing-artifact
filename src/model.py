"""
Text-only classifiers built on top of a HuggingFace encoder.

Stage 1 baseline: shared encoder + one task-specific linear head.
Stage 2 baseline: shared encoder + content head + expression head + joint head.
"""

import torch
import torch.nn as nn
from transformers import AutoModel


class _GradientReverse(torch.autograd.Function):
    """Identity in the forward pass, sign-reversing scale in the backward pass."""

    @staticmethod
    def forward(ctx, inputs: torch.Tensor, scale: float) -> torch.Tensor:
        ctx.scale = float(scale)
        return inputs.view_as(inputs)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        return -ctx.scale * grad_output, None


def gradient_reverse(inputs: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    return _GradientReverse.apply(inputs, scale)


class TextOnlyClassifier(nn.Module):
    """RoBERTa-large (or any HF encoder) + linear classification head."""

    def __init__(
        self,
        model_name: str = "roberta-large",
        num_labels: int = 2,
        dropout: float = 0.1,
        **model_kwargs,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, **model_kwargs)
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Returns logits of shape (batch, num_labels)."""
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        # Use [CLS] token representation
        cls_repr = outputs.last_hidden_state[:, 0, :]
        cls_repr = self.dropout(cls_repr)
        logits = self.classifier(cls_repr)
        return logits


class TwoDimensionalClassifier(nn.Module):
    """Shared encoder with explicit content/expression heads and a 4-way calibrator."""

    def __init__(
        self,
        model_name: str = "roberta-large",
        dropout: float = 0.1,
        **model_kwargs,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, **model_kwargs)
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.content_head = nn.Linear(hidden_size, 2)
        self.expression_head = nn.Linear(hidden_size, 2)
        self.joint_classifier = nn.Linear(hidden_size + 4, 4)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return content, expression, and HH/HA/AH/AA logits."""
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_repr = self.dropout(outputs.last_hidden_state[:, 0, :])
        content_logits = self.content_head(cls_repr)
        expression_logits = self.expression_head(cls_repr)
        joint_features = torch.cat([cls_repr, content_logits, expression_logits], dim=-1)
        four_way_logits = self.joint_classifier(joint_features)
        return {
            "content_logits": content_logits,
            "expression_logits": expression_logits,
            "four_way_logits": four_way_logits,
        }


class TwoDimensionalRstClassifier(nn.Module):
    """Stage 2 classifier augmented with precomputed RST/discourse motif features."""

    def __init__(
        self,
        model_name: str = "roberta-large",
        rst_dim: int = 414,
        rst_hidden: int = 128,
        dropout: float = 0.1,
        **model_kwargs,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, **model_kwargs)
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.rst_projector = nn.Sequential(
            nn.LayerNorm(rst_dim),
            nn.Linear(rst_dim, rst_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        head_input = hidden_size + rst_hidden
        self.content_head = nn.Linear(head_input, 2)
        self.expression_head = nn.Linear(head_input, 2)
        self.joint_classifier = nn.Linear(head_input + 4, 4)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        rst_features: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Return content, expression, and HH/HA/AH/AA logits."""
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_repr = self.dropout(outputs.last_hidden_state[:, 0, :])
        rst_repr = self.rst_projector(rst_features)
        shared_repr = torch.cat([cls_repr, rst_repr], dim=-1)
        content_logits = self.content_head(shared_repr)
        expression_logits = self.expression_head(shared_repr)
        joint_features = torch.cat([shared_repr, content_logits, expression_logits], dim=-1)
        four_way_logits = self.joint_classifier(joint_features)
        return {
            "content_logits": content_logits,
            "expression_logits": expression_logits,
            "four_way_logits": four_way_logits,
        }


class TwoDimensionalRstContentOnlyClassifier(nn.Module):
    """Stage 2 classifier where RST features only support the content head."""

    def __init__(
        self,
        model_name: str = "roberta-large",
        rst_dim: int = 414,
        rst_hidden: int = 128,
        dropout: float = 0.1,
        **model_kwargs,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, **model_kwargs)
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.rst_projector = nn.Sequential(
            nn.LayerNorm(rst_dim),
            nn.Linear(rst_dim, rst_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.content_head = nn.Linear(hidden_size + rst_hidden, 2)
        self.expression_head = nn.Linear(hidden_size, 2)
        self.joint_classifier = nn.Linear(hidden_size + 4, 4)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        rst_features: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Return logits with RST restricted to content-side evidence."""
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_repr = self.dropout(outputs.last_hidden_state[:, 0, :])
        rst_repr = self.rst_projector(rst_features)
        content_features = torch.cat([cls_repr, rst_repr], dim=-1)
        content_logits = self.content_head(content_features)
        expression_logits = self.expression_head(cls_repr)
        joint_features = torch.cat([cls_repr, content_logits, expression_logits], dim=-1)
        four_way_logits = self.joint_classifier(joint_features)
        return {
            "content_logits": content_logits,
            "expression_logits": expression_logits,
            "four_way_logits": four_way_logits,
        }


class TwoDimensionalFeatureClassifier(nn.Module):
    """Stage 2 classifier with separately routed content/expression features."""

    def __init__(
        self,
        model_name: str = "roberta-large",
        content_feature_dim: int = 0,
        expression_feature_dim: int = 0,
        content_feature_hidden: int = 128,
        expression_feature_hidden: int = 64,
        dropout: float = 0.1,
        **model_kwargs,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, **model_kwargs)
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.content_feature_dim = int(content_feature_dim)
        self.expression_feature_dim = int(expression_feature_dim)

        self.content_feature_projector = self._make_projector(
            self.content_feature_dim,
            content_feature_hidden,
            dropout,
        )
        self.expression_feature_projector = self._make_projector(
            self.expression_feature_dim,
            expression_feature_hidden,
            dropout,
        )

        content_extra = content_feature_hidden if self.content_feature_projector is not None else 0
        expression_extra = expression_feature_hidden if self.expression_feature_projector is not None else 0
        self.content_head = nn.Linear(hidden_size + content_extra, 2)
        self.expression_head = nn.Linear(hidden_size + expression_extra, 2)
        self.joint_classifier = nn.Linear(hidden_size + 4, 4)

    @staticmethod
    def _make_projector(feature_dim: int, hidden_dim: int, dropout: float) -> nn.Module | None:
        if int(feature_dim) <= 0:
            return None
        return nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        content_features: torch.Tensor | None = None,
        expression_features: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return logits with content/expression features kept on their own side."""
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_repr = self.dropout(outputs.last_hidden_state[:, 0, :])

        content_repr = cls_repr
        if self.content_feature_projector is not None:
            if content_features is None:
                raise ValueError("content_features are required by this model")
            content_repr = torch.cat(
                [cls_repr, self.content_feature_projector(content_features)],
                dim=-1,
            )

        expression_repr = cls_repr
        if self.expression_feature_projector is not None:
            if expression_features is None:
                raise ValueError("expression_features are required by this model")
            expression_repr = torch.cat(
                [cls_repr, self.expression_feature_projector(expression_features)],
                dim=-1,
            )

        content_logits = self.content_head(content_repr)
        expression_logits = self.expression_head(expression_repr)
        joint_features = torch.cat([cls_repr, content_logits, expression_logits], dim=-1)
        four_way_logits = self.joint_classifier(joint_features)
        return {
            "content_logits": content_logits,
            "expression_logits": expression_logits,
            "four_way_logits": four_way_logits,
        }


class FlatFeatureClassifier(nn.Module):
    """Flat four-way classifier over [CLS] plus all continuous feature groups."""

    def __init__(
        self,
        model_name: str = "roberta-large",
        content_feature_dim: int = 0,
        expression_feature_dim: int = 0,
        feature_hidden: int = 256,
        dropout: float = 0.1,
        **model_kwargs,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, **model_kwargs)
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.content_feature_dim = int(content_feature_dim)
        self.expression_feature_dim = int(expression_feature_dim)
        self.flat_feature_marker = nn.Parameter(torch.zeros(1), requires_grad=False)
        total_feature_dim = self.content_feature_dim + self.expression_feature_dim
        self.feature_projector = (
            nn.Sequential(
                nn.LayerNorm(total_feature_dim),
                nn.Linear(total_feature_dim, feature_hidden),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            if total_feature_dim > 0
            else None
        )
        self.classifier = nn.Linear(hidden_size + (feature_hidden if self.feature_projector else 0), 4)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        content_features: torch.Tensor | None = None,
        expression_features: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_repr = self.dropout(outputs.last_hidden_state[:, 0, :])
        parts = [cls_repr]
        if self.feature_projector is not None:
            feature_parts = []
            if self.content_feature_dim > 0:
                if content_features is None:
                    raise ValueError("content_features are required by this model")
                feature_parts.append(content_features)
            if self.expression_feature_dim > 0:
                if expression_features is None:
                    raise ValueError("expression_features are required by this model")
                feature_parts.append(expression_features)
            all_features = torch.cat(feature_parts, dim=-1)
            parts.append(self.feature_projector(all_features))
        return {"four_way_logits": self.classifier(torch.cat(parts, dim=-1))}


class TwoDimensionalDisentangledFeatureClassifier(nn.Module):
    """Routed feature model with gated fusion and adversarial branch disentanglement."""

    def __init__(
        self,
        model_name: str = "roberta-large",
        content_feature_dim: int = 0,
        expression_feature_dim: int = 0,
        content_feature_hidden: int = 128,
        expression_feature_hidden: int = 64,
        joint_hidden: int = 256,
        adversarial_lambda: float = 1.0,
        dropout: float = 0.1,
        **model_kwargs,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, **model_kwargs)
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.content_feature_dim = int(content_feature_dim)
        self.expression_feature_dim = int(expression_feature_dim)
        self.adversarial_lambda = float(adversarial_lambda)
        self.disentangled_marker = nn.Parameter(torch.zeros(1), requires_grad=False)

        self.content_feature_projector = TwoDimensionalFeatureClassifier._make_projector(
            self.content_feature_dim,
            content_feature_hidden,
            dropout,
        )
        self.expression_feature_projector = TwoDimensionalFeatureClassifier._make_projector(
            self.expression_feature_dim,
            expression_feature_hidden,
            dropout,
        )

        content_extra = content_feature_hidden if self.content_feature_projector is not None else 0
        expression_extra = expression_feature_hidden if self.expression_feature_projector is not None else 0
        content_dim = hidden_size + content_extra
        expression_dim = hidden_size + expression_extra

        self.content_head = nn.Linear(content_dim, 2)
        self.expression_head = nn.Linear(expression_dim, 2)
        self.content_joint_projector = nn.Sequential(
            nn.LayerNorm(content_dim),
            nn.Linear(content_dim, joint_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.expression_joint_projector = nn.Sequential(
            nn.LayerNorm(expression_dim),
            nn.Linear(expression_dim, joint_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gate_layer = nn.Linear(hidden_size + 4, joint_hidden)
        self.joint_classifier = nn.Linear(hidden_size + joint_hidden + 4, 4)

        self.content_to_expression_adv = nn.Linear(content_dim, 2)
        self.expression_to_content_adv = nn.Linear(expression_dim, 2)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        content_features: torch.Tensor | None = None,
        expression_features: torch.Tensor | None = None,
        adversarial_lambda: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return branch logits, gated four-way logits, and adversarial probes."""
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_repr = self.dropout(outputs.last_hidden_state[:, 0, :])

        content_repr = cls_repr
        if self.content_feature_projector is not None:
            if content_features is None:
                raise ValueError("content_features are required by this model")
            content_repr = torch.cat(
                [cls_repr, self.content_feature_projector(content_features)],
                dim=-1,
            )

        expression_repr = cls_repr
        if self.expression_feature_projector is not None:
            if expression_features is None:
                raise ValueError("expression_features are required by this model")
            expression_repr = torch.cat(
                [cls_repr, self.expression_feature_projector(expression_features)],
                dim=-1,
            )

        content_logits = self.content_head(content_repr)
        expression_logits = self.expression_head(expression_repr)
        content_joint = self.content_joint_projector(content_repr)
        expression_joint = self.expression_joint_projector(expression_repr)
        gate_inputs = torch.cat([cls_repr, content_logits, expression_logits], dim=-1)
        gate = torch.sigmoid(self.gate_layer(gate_inputs))
        fused = gate * content_joint + (1.0 - gate) * expression_joint
        joint_features = torch.cat([cls_repr, fused, content_logits, expression_logits], dim=-1)
        four_way_logits = self.joint_classifier(joint_features)

        grl_scale = self.adversarial_lambda if adversarial_lambda is None else float(adversarial_lambda)
        adv_expression_from_content = self.content_to_expression_adv(
            gradient_reverse(content_repr, grl_scale)
        )
        adv_content_from_expression = self.expression_to_content_adv(
            gradient_reverse(expression_repr, grl_scale)
        )
        return {
            "content_logits": content_logits,
            "expression_logits": expression_logits,
            "four_way_logits": four_way_logits,
            "adv_expression_from_content_logits": adv_expression_from_content,
            "adv_content_from_expression_logits": adv_content_from_expression,
            "gate_values": gate,
        }


class TwoDimensionalFixedAverageFeatureClassifier(TwoDimensionalDisentangledFeatureClassifier):
    """Routed feature model with fixed average composition instead of a learned gate."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        hidden_size = self.encoder.config.hidden_size
        joint_hidden = self.joint_classifier.in_features - hidden_size - 4
        self.fixed_average_marker = nn.Parameter(torch.zeros(1), requires_grad=False)
        self.joint_classifier = nn.Linear(hidden_size + joint_hidden + 4, 4)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        content_features: torch.Tensor | None = None,
        expression_features: torch.Tensor | None = None,
        adversarial_lambda: float | None = None,
    ) -> dict[str, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_repr = self.dropout(outputs.last_hidden_state[:, 0, :])

        content_repr = cls_repr
        if self.content_feature_projector is not None:
            if content_features is None:
                raise ValueError("content_features are required by this model")
            content_repr = torch.cat([cls_repr, self.content_feature_projector(content_features)], dim=-1)

        expression_repr = cls_repr
        if self.expression_feature_projector is not None:
            if expression_features is None:
                raise ValueError("expression_features are required by this model")
            expression_repr = torch.cat([cls_repr, self.expression_feature_projector(expression_features)], dim=-1)

        content_logits = self.content_head(content_repr)
        expression_logits = self.expression_head(expression_repr)
        content_joint = self.content_joint_projector(content_repr)
        expression_joint = self.expression_joint_projector(expression_repr)
        fused = 0.5 * content_joint + 0.5 * expression_joint
        joint_features = torch.cat([cls_repr, fused, content_logits, expression_logits], dim=-1)
        four_way_logits = self.joint_classifier(joint_features)

        grl_scale = self.adversarial_lambda if adversarial_lambda is None else float(adversarial_lambda)
        return {
            "content_logits": content_logits,
            "expression_logits": expression_logits,
            "four_way_logits": four_way_logits,
            "adv_expression_from_content_logits": self.content_to_expression_adv(
                gradient_reverse(content_repr, grl_scale)
            ),
            "adv_content_from_expression_logits": self.expression_to_content_adv(
                gradient_reverse(expression_repr, grl_scale)
            ),
            "gate_values": torch.full_like(content_joint, 0.5),
        }


class TwoDimensionalConcatCompositionFeatureClassifier(TwoDimensionalDisentangledFeatureClassifier):
    """Routed feature model that concatenates both branch representations without gating."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        hidden_size = self.encoder.config.hidden_size
        joint_hidden = self.joint_classifier.in_features - hidden_size - 4
        self.concat_composition_marker = nn.Parameter(torch.zeros(1), requires_grad=False)
        self.joint_classifier = nn.Linear(hidden_size + 2 * joint_hidden + 4, 4)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        content_features: torch.Tensor | None = None,
        expression_features: torch.Tensor | None = None,
        adversarial_lambda: float | None = None,
    ) -> dict[str, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_repr = self.dropout(outputs.last_hidden_state[:, 0, :])

        content_repr = cls_repr
        if self.content_feature_projector is not None:
            if content_features is None:
                raise ValueError("content_features are required by this model")
            content_repr = torch.cat([cls_repr, self.content_feature_projector(content_features)], dim=-1)

        expression_repr = cls_repr
        if self.expression_feature_projector is not None:
            if expression_features is None:
                raise ValueError("expression_features are required by this model")
            expression_repr = torch.cat([cls_repr, self.expression_feature_projector(expression_features)], dim=-1)

        content_logits = self.content_head(content_repr)
        expression_logits = self.expression_head(expression_repr)
        content_joint = self.content_joint_projector(content_repr)
        expression_joint = self.expression_joint_projector(expression_repr)
        joint_features = torch.cat(
            [cls_repr, content_joint, expression_joint, content_logits, expression_logits],
            dim=-1,
        )
        four_way_logits = self.joint_classifier(joint_features)

        grl_scale = self.adversarial_lambda if adversarial_lambda is None else float(adversarial_lambda)
        return {
            "content_logits": content_logits,
            "expression_logits": expression_logits,
            "four_way_logits": four_way_logits,
            "adv_expression_from_content_logits": self.content_to_expression_adv(
                gradient_reverse(content_repr, grl_scale)
            ),
            "adv_content_from_expression_logits": self.expression_to_content_adv(
                gradient_reverse(expression_repr, grl_scale)
            ),
        }


class ResidualAdapter(nn.Module):
    """Small branch-specific adapter over a shared encoder representation."""

    def __init__(self, hidden_size: int, bottleneck: int = 128, dropout: float = 0.1):
        super().__init__()
        self.layers = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, bottleneck),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck, hidden_size),
            nn.Dropout(dropout),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs + self.layers(inputs)


class TwoDimensionalAdapterFeatureClassifier(TwoDimensionalDisentangledFeatureClassifier):
    """Shared encoder with separate content/expression adapters before routed heads."""

    def __init__(
        self,
        model_name: str = "roberta-large",
        content_feature_dim: int = 0,
        expression_feature_dim: int = 0,
        content_feature_hidden: int = 128,
        expression_feature_hidden: int = 64,
        adapter_hidden: int = 128,
        joint_hidden: int = 256,
        adversarial_lambda: float = 1.0,
        dropout: float = 0.1,
        **model_kwargs,
    ):
        super().__init__(
            model_name=model_name,
            content_feature_dim=content_feature_dim,
            expression_feature_dim=expression_feature_dim,
            content_feature_hidden=content_feature_hidden,
            expression_feature_hidden=expression_feature_hidden,
            joint_hidden=joint_hidden,
            adversarial_lambda=adversarial_lambda,
            dropout=dropout,
            **model_kwargs,
        )
        hidden_size = self.encoder.config.hidden_size
        self.adapter_feature_marker = nn.Parameter(torch.zeros(1), requires_grad=False)
        self.content_adapter = ResidualAdapter(hidden_size, adapter_hidden, dropout)
        self.expression_adapter = ResidualAdapter(hidden_size, adapter_hidden, dropout)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        content_features: torch.Tensor | None = None,
        expression_features: torch.Tensor | None = None,
        adversarial_lambda: float | None = None,
    ) -> dict[str, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        shared_cls = self.dropout(outputs.last_hidden_state[:, 0, :])
        content_cls = self.content_adapter(shared_cls)
        expression_cls = self.expression_adapter(shared_cls)

        content_repr = content_cls
        if self.content_feature_projector is not None:
            if content_features is None:
                raise ValueError("content_features are required by this model")
            content_repr = torch.cat(
                [content_cls, self.content_feature_projector(content_features)],
                dim=-1,
            )

        expression_repr = expression_cls
        if self.expression_feature_projector is not None:
            if expression_features is None:
                raise ValueError("expression_features are required by this model")
            expression_repr = torch.cat(
                [expression_cls, self.expression_feature_projector(expression_features)],
                dim=-1,
            )

        content_logits = self.content_head(content_repr)
        expression_logits = self.expression_head(expression_repr)
        content_joint = self.content_joint_projector(content_repr)
        expression_joint = self.expression_joint_projector(expression_repr)
        gate_inputs = torch.cat([shared_cls, content_logits, expression_logits], dim=-1)
        gate = torch.sigmoid(self.gate_layer(gate_inputs))
        fused = gate * content_joint + (1.0 - gate) * expression_joint
        joint_features = torch.cat([shared_cls, fused, content_logits, expression_logits], dim=-1)
        four_way_logits = self.joint_classifier(joint_features)

        grl_scale = self.adversarial_lambda if adversarial_lambda is None else float(adversarial_lambda)
        return {
            "content_logits": content_logits,
            "expression_logits": expression_logits,
            "four_way_logits": four_way_logits,
            "adv_expression_from_content_logits": self.content_to_expression_adv(
                gradient_reverse(content_repr, grl_scale)
            ),
            "adv_content_from_expression_logits": self.expression_to_content_adv(
                gradient_reverse(expression_repr, grl_scale)
            ),
            "gate_values": gate,
        }


class TwoDimensionalDualEncoderFeatureClassifier(nn.Module):
    """Separate content/expression encoders with the same routed supervision heads."""

    def __init__(
        self,
        model_name: str = "roberta-large",
        content_feature_dim: int = 0,
        expression_feature_dim: int = 0,
        content_feature_hidden: int = 128,
        expression_feature_hidden: int = 64,
        joint_hidden: int = 256,
        adversarial_lambda: float = 1.0,
        dropout: float = 0.1,
        **model_kwargs,
    ):
        super().__init__()
        self.content_encoder = AutoModel.from_pretrained(model_name, **model_kwargs)
        self.expression_encoder = AutoModel.from_pretrained(model_name, **model_kwargs)
        hidden_size = self.content_encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.content_feature_dim = int(content_feature_dim)
        self.expression_feature_dim = int(expression_feature_dim)
        self.adversarial_lambda = float(adversarial_lambda)
        self.dual_encoder_feature_marker = nn.Parameter(torch.zeros(1), requires_grad=False)

        self.content_feature_projector = TwoDimensionalFeatureClassifier._make_projector(
            self.content_feature_dim,
            content_feature_hidden,
            dropout,
        )
        self.expression_feature_projector = TwoDimensionalFeatureClassifier._make_projector(
            self.expression_feature_dim,
            expression_feature_hidden,
            dropout,
        )

        content_extra = content_feature_hidden if self.content_feature_projector is not None else 0
        expression_extra = expression_feature_hidden if self.expression_feature_projector is not None else 0
        content_dim = hidden_size + content_extra
        expression_dim = hidden_size + expression_extra

        self.content_head = nn.Linear(content_dim, 2)
        self.expression_head = nn.Linear(expression_dim, 2)
        self.content_joint_projector = nn.Sequential(
            nn.LayerNorm(content_dim),
            nn.Linear(content_dim, joint_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.expression_joint_projector = nn.Sequential(
            nn.LayerNorm(expression_dim),
            nn.Linear(expression_dim, joint_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gate_layer = nn.Linear(hidden_size + 4, joint_hidden)
        self.joint_classifier = nn.Linear(hidden_size + joint_hidden + 4, 4)
        self.content_to_expression_adv = nn.Linear(content_dim, 2)
        self.expression_to_content_adv = nn.Linear(expression_dim, 2)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        content_features: torch.Tensor | None = None,
        expression_features: torch.Tensor | None = None,
        adversarial_lambda: float | None = None,
    ) -> dict[str, torch.Tensor]:
        content_outputs = self.content_encoder(input_ids=input_ids, attention_mask=attention_mask)
        expression_outputs = self.expression_encoder(input_ids=input_ids, attention_mask=attention_mask)
        content_cls = self.dropout(content_outputs.last_hidden_state[:, 0, :])
        expression_cls = self.dropout(expression_outputs.last_hidden_state[:, 0, :])
        joint_cls = 0.5 * (content_cls + expression_cls)

        content_repr = content_cls
        if self.content_feature_projector is not None:
            if content_features is None:
                raise ValueError("content_features are required by this model")
            content_repr = torch.cat(
                [content_cls, self.content_feature_projector(content_features)],
                dim=-1,
            )

        expression_repr = expression_cls
        if self.expression_feature_projector is not None:
            if expression_features is None:
                raise ValueError("expression_features are required by this model")
            expression_repr = torch.cat(
                [expression_cls, self.expression_feature_projector(expression_features)],
                dim=-1,
            )

        content_logits = self.content_head(content_repr)
        expression_logits = self.expression_head(expression_repr)
        content_joint = self.content_joint_projector(content_repr)
        expression_joint = self.expression_joint_projector(expression_repr)
        gate_inputs = torch.cat([joint_cls, content_logits, expression_logits], dim=-1)
        gate = torch.sigmoid(self.gate_layer(gate_inputs))
        fused = gate * content_joint + (1.0 - gate) * expression_joint
        joint_features = torch.cat([joint_cls, fused, content_logits, expression_logits], dim=-1)
        four_way_logits = self.joint_classifier(joint_features)

        grl_scale = self.adversarial_lambda if adversarial_lambda is None else float(adversarial_lambda)
        return {
            "content_logits": content_logits,
            "expression_logits": expression_logits,
            "four_way_logits": four_way_logits,
            "adv_expression_from_content_logits": self.content_to_expression_adv(
                gradient_reverse(content_repr, grl_scale)
            ),
            "adv_content_from_expression_logits": self.expression_to_content_adv(
                gradient_reverse(expression_repr, grl_scale)
            ),
            "gate_values": gate,
        }


class TwoDimensionalDualEncoderEntityTextFeatureClassifier(TwoDimensionalDualEncoderFeatureClassifier):
    """Dual encoders plus explicit entity/coherence text on the content branch."""

    def __init__(
        self,
        model_name: str = "roberta-large",
        content_feature_dim: int = 0,
        expression_feature_dim: int = 0,
        content_feature_hidden: int = 128,
        expression_feature_hidden: int = 64,
        entity_text_hidden: int = 128,
        joint_hidden: int = 256,
        adversarial_lambda: float = 1.0,
        dropout: float = 0.1,
        **model_kwargs,
    ):
        nn.Module.__init__(self)
        self.content_encoder = AutoModel.from_pretrained(model_name, **model_kwargs)
        self.expression_encoder = AutoModel.from_pretrained(model_name, **model_kwargs)
        hidden_size = self.content_encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.content_feature_dim = int(content_feature_dim)
        self.expression_feature_dim = int(expression_feature_dim)
        self.adversarial_lambda = float(adversarial_lambda)
        self.dual_entity_text_feature_marker = nn.Parameter(torch.zeros(1), requires_grad=False)

        self.content_feature_projector = TwoDimensionalFeatureClassifier._make_projector(
            self.content_feature_dim,
            content_feature_hidden,
            dropout,
        )
        self.expression_feature_projector = TwoDimensionalFeatureClassifier._make_projector(
            self.expression_feature_dim,
            expression_feature_hidden,
            dropout,
        )
        self.entity_text_projector = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, entity_text_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        content_extra = content_feature_hidden if self.content_feature_projector is not None else 0
        expression_extra = expression_feature_hidden if self.expression_feature_projector is not None else 0
        content_dim = hidden_size + content_extra + entity_text_hidden
        expression_dim = hidden_size + expression_extra

        self.content_head = nn.Linear(content_dim, 2)
        self.expression_head = nn.Linear(expression_dim, 2)
        self.content_joint_projector = nn.Sequential(
            nn.LayerNorm(content_dim),
            nn.Linear(content_dim, joint_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.expression_joint_projector = nn.Sequential(
            nn.LayerNorm(expression_dim),
            nn.Linear(expression_dim, joint_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gate_layer = nn.Linear(hidden_size + 4, joint_hidden)
        self.joint_classifier = nn.Linear(hidden_size + joint_hidden + 4, 4)
        self.content_to_expression_adv = nn.Linear(content_dim, 2)
        self.expression_to_content_adv = nn.Linear(expression_dim, 2)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        content_features: torch.Tensor | None = None,
        expression_features: torch.Tensor | None = None,
        content_input_ids: torch.Tensor | None = None,
        content_attention_mask: torch.Tensor | None = None,
        adversarial_lambda: float | None = None,
    ) -> dict[str, torch.Tensor]:
        if content_input_ids is None or content_attention_mask is None:
            raise ValueError("content entity text inputs are required by this model")

        content_outputs = self.content_encoder(input_ids=input_ids, attention_mask=attention_mask)
        expression_outputs = self.expression_encoder(input_ids=input_ids, attention_mask=attention_mask)
        entity_outputs = self.content_encoder(
            input_ids=content_input_ids,
            attention_mask=content_attention_mask,
        )
        content_cls = self.dropout(content_outputs.last_hidden_state[:, 0, :])
        expression_cls = self.dropout(expression_outputs.last_hidden_state[:, 0, :])
        entity_repr = self.entity_text_projector(
            self.dropout(entity_outputs.last_hidden_state[:, 0, :])
        )
        joint_cls = 0.5 * (content_cls + expression_cls)

        content_parts = [content_cls]
        if self.content_feature_projector is not None:
            if content_features is None:
                raise ValueError("content_features are required by this model")
            content_parts.append(self.content_feature_projector(content_features))
        content_parts.append(entity_repr)
        content_repr = torch.cat(content_parts, dim=-1)

        expression_repr = expression_cls
        if self.expression_feature_projector is not None:
            if expression_features is None:
                raise ValueError("expression_features are required by this model")
            expression_repr = torch.cat(
                [expression_cls, self.expression_feature_projector(expression_features)],
                dim=-1,
            )

        content_logits = self.content_head(content_repr)
        expression_logits = self.expression_head(expression_repr)
        content_joint = self.content_joint_projector(content_repr)
        expression_joint = self.expression_joint_projector(expression_repr)
        gate_inputs = torch.cat([joint_cls, content_logits, expression_logits], dim=-1)
        gate = torch.sigmoid(self.gate_layer(gate_inputs))
        fused = gate * content_joint + (1.0 - gate) * expression_joint
        joint_features = torch.cat([joint_cls, fused, content_logits, expression_logits], dim=-1)
        four_way_logits = self.joint_classifier(joint_features)

        grl_scale = self.adversarial_lambda if adversarial_lambda is None else float(adversarial_lambda)
        return {
            "content_logits": content_logits,
            "expression_logits": expression_logits,
            "four_way_logits": four_way_logits,
            "adv_expression_from_content_logits": self.content_to_expression_adv(
                gradient_reverse(content_repr, grl_scale)
            ),
            "adv_content_from_expression_logits": self.expression_to_content_adv(
                gradient_reverse(expression_repr, grl_scale)
            ),
            "gate_values": gate,
        }


class FeatureBucketEncoder(nn.Module):
    """Encode per-feature quantile bucket ids as a learned structure token."""

    def __init__(
        self,
        num_features: int,
        num_buckets: int,
        embed_dim: int,
        output_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_features = int(num_features)
        self.num_buckets = int(num_buckets)
        if self.num_features <= 0:
            raise ValueError("num_features must be positive")
        if self.num_buckets <= 0:
            raise ValueError("num_buckets must be positive")
        self.feature_embedding = nn.Embedding(self.num_features, embed_dim)
        self.bucket_embedding = nn.Embedding(self.num_buckets, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)
        self.attention = nn.Linear(embed_dim, 1)
        self.output = nn.Sequential(
            nn.Linear(embed_dim, output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.register_buffer("feature_ids", torch.arange(self.num_features, dtype=torch.long), persistent=False)

    def forward(self, bucket_ids: torch.Tensor) -> torch.Tensor:
        if bucket_ids.shape[-1] != self.num_features:
            raise ValueError(
                f"Expected {self.num_features} bucket features, got {bucket_ids.shape[-1]}"
            )
        clipped = bucket_ids.clamp(min=0, max=self.num_buckets - 1)
        feature_ids = self.feature_ids.unsqueeze(0).expand_as(clipped)
        tokens = self.feature_embedding(feature_ids) + self.bucket_embedding(clipped)
        tokens = self.norm(tokens)
        weights = torch.softmax(self.attention(tokens).squeeze(-1), dim=-1).unsqueeze(-1)
        pooled = (tokens * weights).sum(dim=1)
        return self.output(pooled)


class PerFeatureBucketTokenEncoder(nn.Module):
    """Encode quantile bucket ids with feature-specific learnable bucket tokens."""

    def __init__(
        self,
        num_features: int,
        num_buckets: int,
        tokens_per_bucket: int,
        embed_dim: int,
        output_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_features = int(num_features)
        self.num_buckets = int(num_buckets)
        self.tokens_per_bucket = int(tokens_per_bucket)
        if self.num_features <= 0:
            raise ValueError("num_features must be positive")
        if self.num_buckets <= 0:
            raise ValueError("num_buckets must be positive")
        if self.tokens_per_bucket <= 0:
            raise ValueError("tokens_per_bucket must be positive")
        self.bucket_tokens = nn.Parameter(
            torch.empty(self.num_features, self.num_buckets, self.tokens_per_bucket, embed_dim)
        )
        self.feature_embedding = nn.Parameter(torch.empty(self.num_features, 1, embed_dim))
        self.token_embedding = nn.Parameter(torch.empty(1, self.tokens_per_bucket, embed_dim))
        self.norm = nn.LayerNorm(embed_dim)
        self.attention = nn.Linear(embed_dim, 1)
        self.output = nn.Sequential(
            nn.Linear(embed_dim, output_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.register_buffer("feature_ids", torch.arange(self.num_features, dtype=torch.long), persistent=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.bucket_tokens, mean=0.0, std=0.02)
        nn.init.normal_(self.feature_embedding, mean=0.0, std=0.02)
        nn.init.normal_(self.token_embedding, mean=0.0, std=0.02)

    def forward(self, bucket_ids: torch.Tensor) -> torch.Tensor:
        if bucket_ids.shape[-1] != self.num_features:
            raise ValueError(
                f"Expected {self.num_features} bucket features, got {bucket_ids.shape[-1]}"
            )
        clipped = bucket_ids.clamp(min=0, max=self.num_buckets - 1)
        feature_ids = self.feature_ids.unsqueeze(0).expand_as(clipped)
        tokens = self.bucket_tokens[feature_ids, clipped]
        tokens = tokens + self.feature_embedding.unsqueeze(0) + self.token_embedding.unsqueeze(0)
        batch_size = tokens.shape[0]
        tokens = tokens.reshape(batch_size, self.num_features * self.tokens_per_bucket, -1)
        tokens = self.norm(tokens)
        weights = torch.softmax(self.attention(tokens).squeeze(-1), dim=-1).unsqueeze(-1)
        pooled = (tokens * weights).sum(dim=1)
        return self.output(pooled)


class PerFeatureBucketSequenceEncoder(nn.Module):
    """Return feature-specific bucket vectors as extra Transformer input tokens."""

    def __init__(
        self,
        num_features: int,
        num_buckets: int,
        tokens_per_bucket: int,
        embed_dim: int,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.num_features = int(num_features)
        self.num_buckets = int(num_buckets)
        self.tokens_per_bucket = int(tokens_per_bucket)
        if self.num_features <= 0:
            raise ValueError("num_features must be positive")
        if self.num_buckets <= 0:
            raise ValueError("num_buckets must be positive")
        if self.tokens_per_bucket <= 0:
            raise ValueError("tokens_per_bucket must be positive")
        self.bucket_tokens = nn.Parameter(
            torch.empty(self.num_features, self.num_buckets, self.tokens_per_bucket, embed_dim)
        )
        self.feature_embedding = nn.Parameter(torch.empty(self.num_features, 1, embed_dim))
        self.token_embedding = nn.Parameter(torch.empty(1, self.tokens_per_bucket, embed_dim))
        self.norm = nn.LayerNorm(embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("feature_ids", torch.arange(self.num_features, dtype=torch.long), persistent=False)
        self.reset_parameters()

    @property
    def num_tokens(self) -> int:
        return self.num_features * self.tokens_per_bucket

    def reset_parameters(self) -> None:
        nn.init.normal_(self.bucket_tokens, mean=0.0, std=0.02)
        nn.init.normal_(self.feature_embedding, mean=0.0, std=0.02)
        nn.init.normal_(self.token_embedding, mean=0.0, std=0.02)

    def forward(self, bucket_ids: torch.Tensor) -> torch.Tensor:
        if bucket_ids.shape[-1] != self.num_features:
            raise ValueError(
                f"Expected {self.num_features} bucket features, got {bucket_ids.shape[-1]}"
            )
        clipped = bucket_ids.clamp(min=0, max=self.num_buckets - 1)
        feature_ids = self.feature_ids.unsqueeze(0).expand_as(clipped)
        tokens = self.bucket_tokens[feature_ids, clipped]
        tokens = tokens + self.feature_embedding.unsqueeze(0) + self.token_embedding.unsqueeze(0)
        batch_size = tokens.shape[0]
        tokens = tokens.reshape(batch_size, self.num_tokens, -1)
        return self.dropout(self.norm(tokens))


class TwoDimensionalEntityBucketFeatureClassifier(nn.Module):
    """Routed model that replaces continuous entity stats with feature-specific bucket tokens."""

    def __init__(
        self,
        model_name: str = "roberta-large",
        content_feature_dim: int = 0,
        expression_feature_dim: int = 0,
        entity_bucket_feature_count: int = 0,
        num_feature_buckets: int = 8,
        bucket_tokens_per_feature: int = 4,
        bucket_embed_dim: int = 32,
        content_feature_hidden: int = 128,
        expression_feature_hidden: int = 64,
        entity_bucket_hidden: int = 128,
        joint_hidden: int = 256,
        adversarial_lambda: float = 1.0,
        dropout: float = 0.1,
        **model_kwargs,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, **model_kwargs)
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.content_feature_dim = int(content_feature_dim)
        self.expression_feature_dim = int(expression_feature_dim)
        self.adversarial_lambda = float(adversarial_lambda)
        self.num_feature_buckets = int(num_feature_buckets)
        self.bucket_tokens_per_feature = int(bucket_tokens_per_feature)
        self.entity_bucket_feature_marker = nn.Parameter(torch.zeros(1), requires_grad=False)

        self.content_feature_projector = TwoDimensionalFeatureClassifier._make_projector(
            self.content_feature_dim,
            content_feature_hidden,
            dropout,
        )
        self.expression_feature_projector = TwoDimensionalFeatureClassifier._make_projector(
            self.expression_feature_dim,
            expression_feature_hidden,
            dropout,
        )
        self.entity_bucket_encoder = (
            PerFeatureBucketTokenEncoder(
                entity_bucket_feature_count,
                self.num_feature_buckets,
                self.bucket_tokens_per_feature,
                bucket_embed_dim,
                entity_bucket_hidden,
                dropout,
            )
            if int(entity_bucket_feature_count) > 0
            else None
        )

        content_extra = content_feature_hidden if self.content_feature_projector is not None else 0
        entity_extra = entity_bucket_hidden if self.entity_bucket_encoder is not None else 0
        expression_extra = expression_feature_hidden if self.expression_feature_projector is not None else 0
        content_dim = hidden_size + content_extra + entity_extra
        expression_dim = hidden_size + expression_extra

        self.content_head = nn.Linear(content_dim, 2)
        self.expression_head = nn.Linear(expression_dim, 2)
        self.content_joint_projector = nn.Sequential(
            nn.LayerNorm(content_dim),
            nn.Linear(content_dim, joint_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.expression_joint_projector = nn.Sequential(
            nn.LayerNorm(expression_dim),
            nn.Linear(expression_dim, joint_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gate_layer = nn.Linear(hidden_size + 4, joint_hidden)
        self.joint_classifier = nn.Linear(hidden_size + joint_hidden + 4, 4)
        self.content_to_expression_adv = nn.Linear(content_dim, 2)
        self.expression_to_content_adv = nn.Linear(expression_dim, 2)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        content_features: torch.Tensor | None = None,
        expression_features: torch.Tensor | None = None,
        content_bucket_ids: torch.Tensor | None = None,
        adversarial_lambda: float | None = None,
    ) -> dict[str, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_repr = self.dropout(outputs.last_hidden_state[:, 0, :])

        content_parts = [cls_repr]
        if self.content_feature_projector is not None:
            if content_features is None:
                raise ValueError("content_features are required by this model")
            content_parts.append(self.content_feature_projector(content_features))
        if self.entity_bucket_encoder is not None:
            if content_bucket_ids is None:
                raise ValueError("content_bucket_ids are required by this model")
            content_parts.append(self.entity_bucket_encoder(content_bucket_ids))
        content_repr = torch.cat(content_parts, dim=-1)

        expression_repr = cls_repr
        if self.expression_feature_projector is not None:
            if expression_features is None:
                raise ValueError("expression_features are required by this model")
            expression_repr = torch.cat(
                [cls_repr, self.expression_feature_projector(expression_features)],
                dim=-1,
            )

        content_logits = self.content_head(content_repr)
        expression_logits = self.expression_head(expression_repr)
        content_joint = self.content_joint_projector(content_repr)
        expression_joint = self.expression_joint_projector(expression_repr)
        gate_inputs = torch.cat([cls_repr, content_logits, expression_logits], dim=-1)
        gate = torch.sigmoid(self.gate_layer(gate_inputs))
        fused = gate * content_joint + (1.0 - gate) * expression_joint
        joint_features = torch.cat([cls_repr, fused, content_logits, expression_logits], dim=-1)
        four_way_logits = self.joint_classifier(joint_features)

        grl_scale = self.adversarial_lambda if adversarial_lambda is None else float(adversarial_lambda)
        return {
            "content_logits": content_logits,
            "expression_logits": expression_logits,
            "four_way_logits": four_way_logits,
            "adv_expression_from_content_logits": self.content_to_expression_adv(
                gradient_reverse(content_repr, grl_scale)
            ),
            "adv_content_from_expression_logits": self.expression_to_content_adv(
                gradient_reverse(expression_repr, grl_scale)
            ),
            "gate_values": gate,
        }


class TwoDimensionalEntityTokenFusionFeatureClassifier(nn.Module):
    """Insert entity feature bucket vectors into the RoBERTa input embedding sequence."""

    def __init__(
        self,
        model_name: str = "roberta-large",
        content_feature_dim: int = 0,
        expression_feature_dim: int = 0,
        entity_bucket_feature_count: int = 0,
        num_feature_buckets: int = 8,
        bucket_tokens_per_feature: int = 1,
        content_feature_hidden: int = 128,
        expression_feature_hidden: int = 64,
        joint_hidden: int = 256,
        adversarial_lambda: float = 1.0,
        dropout: float = 0.1,
        **model_kwargs,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, **model_kwargs)
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.content_feature_dim = int(content_feature_dim)
        self.expression_feature_dim = int(expression_feature_dim)
        self.adversarial_lambda = float(adversarial_lambda)
        self.num_feature_buckets = int(num_feature_buckets)
        self.bucket_tokens_per_feature = int(bucket_tokens_per_feature)
        self.entity_token_fusion_marker = nn.Parameter(torch.zeros(1), requires_grad=False)

        self.entity_token_encoder = (
            PerFeatureBucketSequenceEncoder(
                entity_bucket_feature_count,
                self.num_feature_buckets,
                self.bucket_tokens_per_feature,
                hidden_size,
                dropout,
            )
            if int(entity_bucket_feature_count) > 0
            else None
        )
        self.content_feature_projector = TwoDimensionalFeatureClassifier._make_projector(
            self.content_feature_dim,
            content_feature_hidden,
            dropout,
        )
        self.expression_feature_projector = TwoDimensionalFeatureClassifier._make_projector(
            self.expression_feature_dim,
            expression_feature_hidden,
            dropout,
        )

        content_extra = content_feature_hidden if self.content_feature_projector is not None else 0
        expression_extra = expression_feature_hidden if self.expression_feature_projector is not None else 0
        content_dim = hidden_size + content_extra
        expression_dim = hidden_size + expression_extra

        self.content_head = nn.Linear(content_dim, 2)
        self.expression_head = nn.Linear(expression_dim, 2)
        self.content_joint_projector = nn.Sequential(
            nn.LayerNorm(content_dim),
            nn.Linear(content_dim, joint_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.expression_joint_projector = nn.Sequential(
            nn.LayerNorm(expression_dim),
            nn.Linear(expression_dim, joint_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gate_layer = nn.Linear(hidden_size + 4, joint_hidden)
        self.joint_classifier = nn.Linear(hidden_size + joint_hidden + 4, 4)
        self.content_to_expression_adv = nn.Linear(content_dim, 2)
        self.expression_to_content_adv = nn.Linear(expression_dim, 2)

    def _fused_encoder_outputs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        content_bucket_ids: torch.Tensor,
    ):
        if self.entity_token_encoder is None:
            raise ValueError("entity token encoder is required by this model")
        entity_tokens = self.entity_token_encoder(content_bucket_ids)
        max_total_len = int(getattr(self.encoder.config, "max_position_embeddings", 514)) - 2
        max_text_len = max(2, max_total_len - entity_tokens.shape[1])
        if input_ids.shape[1] > max_text_len:
            input_ids = input_ids[:, :max_text_len]
            attention_mask = attention_mask[:, :max_text_len]

        text_embeds = self.encoder.embeddings.word_embeddings(input_ids)
        cls_embed = text_embeds[:, :1, :]
        rest_embeds = text_embeds[:, 1:, :]
        fused_embeds = torch.cat([cls_embed, entity_tokens, rest_embeds], dim=1)

        cls_mask = attention_mask[:, :1]
        rest_mask = attention_mask[:, 1:]
        entity_mask = torch.ones(
            entity_tokens.shape[:2],
            dtype=attention_mask.dtype,
            device=attention_mask.device,
        )
        fused_attention_mask = torch.cat([cls_mask, entity_mask, rest_mask], dim=1)
        return self.encoder(inputs_embeds=fused_embeds, attention_mask=fused_attention_mask)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        content_features: torch.Tensor | None = None,
        expression_features: torch.Tensor | None = None,
        content_bucket_ids: torch.Tensor | None = None,
        adversarial_lambda: float | None = None,
    ) -> dict[str, torch.Tensor]:
        if content_bucket_ids is None:
            raise ValueError("content_bucket_ids are required by this model")
        outputs = self._fused_encoder_outputs(input_ids, attention_mask, content_bucket_ids)
        cls_repr = self.dropout(outputs.last_hidden_state[:, 0, :])

        content_repr = cls_repr
        if self.content_feature_projector is not None:
            if content_features is None:
                raise ValueError("content_features are required by this model")
            content_repr = torch.cat(
                [cls_repr, self.content_feature_projector(content_features)],
                dim=-1,
            )

        expression_repr = cls_repr
        if self.expression_feature_projector is not None:
            if expression_features is None:
                raise ValueError("expression_features are required by this model")
            expression_repr = torch.cat(
                [cls_repr, self.expression_feature_projector(expression_features)],
                dim=-1,
            )

        content_logits = self.content_head(content_repr)
        expression_logits = self.expression_head(expression_repr)
        content_joint = self.content_joint_projector(content_repr)
        expression_joint = self.expression_joint_projector(expression_repr)
        gate_inputs = torch.cat([cls_repr, content_logits, expression_logits], dim=-1)
        gate = torch.sigmoid(self.gate_layer(gate_inputs))
        fused = gate * content_joint + (1.0 - gate) * expression_joint
        joint_features = torch.cat([cls_repr, fused, content_logits, expression_logits], dim=-1)
        four_way_logits = self.joint_classifier(joint_features)

        grl_scale = self.adversarial_lambda if adversarial_lambda is None else float(adversarial_lambda)
        return {
            "content_logits": content_logits,
            "expression_logits": expression_logits,
            "four_way_logits": four_way_logits,
            "adv_expression_from_content_logits": self.content_to_expression_adv(
                gradient_reverse(content_repr, grl_scale)
            ),
            "adv_content_from_expression_logits": self.expression_to_content_adv(
                gradient_reverse(expression_repr, grl_scale)
            ),
            "gate_values": gate,
        }


class TwoDimensionalBucketFeatureClassifier(nn.Module):
    """Routed model that tokenizes structural feature values into bucket embeddings."""

    def __init__(
        self,
        model_name: str = "roberta-large",
        content_bucket_feature_count: int = 0,
        expression_bucket_feature_count: int = 0,
        num_feature_buckets: int = 8,
        bucket_embed_dim: int = 32,
        content_feature_hidden: int = 128,
        expression_feature_hidden: int = 64,
        joint_hidden: int = 256,
        adversarial_lambda: float = 1.0,
        dropout: float = 0.1,
        **model_kwargs,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, **model_kwargs)
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.adversarial_lambda = float(adversarial_lambda)
        self.num_feature_buckets = int(num_feature_buckets)
        self.bucket_feature_marker = nn.Parameter(torch.zeros(1), requires_grad=False)

        self.content_bucket_encoder = (
            FeatureBucketEncoder(
                content_bucket_feature_count,
                self.num_feature_buckets,
                bucket_embed_dim,
                content_feature_hidden,
                dropout,
            )
            if int(content_bucket_feature_count) > 0
            else None
        )
        self.expression_bucket_encoder = (
            FeatureBucketEncoder(
                expression_bucket_feature_count,
                self.num_feature_buckets,
                bucket_embed_dim,
                expression_feature_hidden,
                dropout,
            )
            if int(expression_bucket_feature_count) > 0
            else None
        )

        content_extra = content_feature_hidden if self.content_bucket_encoder is not None else 0
        expression_extra = expression_feature_hidden if self.expression_bucket_encoder is not None else 0
        content_dim = hidden_size + content_extra
        expression_dim = hidden_size + expression_extra

        self.content_head = nn.Linear(content_dim, 2)
        self.expression_head = nn.Linear(expression_dim, 2)
        self.content_joint_projector = nn.Sequential(
            nn.LayerNorm(content_dim),
            nn.Linear(content_dim, joint_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.expression_joint_projector = nn.Sequential(
            nn.LayerNorm(expression_dim),
            nn.Linear(expression_dim, joint_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gate_layer = nn.Linear(hidden_size + 4, joint_hidden)
        self.joint_classifier = nn.Linear(hidden_size + joint_hidden + 4, 4)
        self.content_to_expression_adv = nn.Linear(content_dim, 2)
        self.expression_to_content_adv = nn.Linear(expression_dim, 2)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        content_features: torch.Tensor | None = None,
        expression_features: torch.Tensor | None = None,
        content_bucket_ids: torch.Tensor | None = None,
        expression_bucket_ids: torch.Tensor | None = None,
        adversarial_lambda: float | None = None,
    ) -> dict[str, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_repr = self.dropout(outputs.last_hidden_state[:, 0, :])

        content_repr = cls_repr
        if self.content_bucket_encoder is not None:
            if content_bucket_ids is None:
                raise ValueError("content_bucket_ids are required by this model")
            content_repr = torch.cat([cls_repr, self.content_bucket_encoder(content_bucket_ids)], dim=-1)

        expression_repr = cls_repr
        if self.expression_bucket_encoder is not None:
            if expression_bucket_ids is None:
                raise ValueError("expression_bucket_ids are required by this model")
            expression_repr = torch.cat(
                [cls_repr, self.expression_bucket_encoder(expression_bucket_ids)],
                dim=-1,
            )

        content_logits = self.content_head(content_repr)
        expression_logits = self.expression_head(expression_repr)
        content_joint = self.content_joint_projector(content_repr)
        expression_joint = self.expression_joint_projector(expression_repr)
        gate_inputs = torch.cat([cls_repr, content_logits, expression_logits], dim=-1)
        gate = torch.sigmoid(self.gate_layer(gate_inputs))
        fused = gate * content_joint + (1.0 - gate) * expression_joint
        joint_features = torch.cat([cls_repr, fused, content_logits, expression_logits], dim=-1)
        four_way_logits = self.joint_classifier(joint_features)

        grl_scale = self.adversarial_lambda if adversarial_lambda is None else float(adversarial_lambda)
        adv_expression_from_content = self.content_to_expression_adv(
            gradient_reverse(content_repr, grl_scale)
        )
        adv_content_from_expression = self.expression_to_content_adv(
            gradient_reverse(expression_repr, grl_scale)
        )
        return {
            "content_logits": content_logits,
            "expression_logits": expression_logits,
            "four_way_logits": four_way_logits,
            "adv_expression_from_content_logits": adv_expression_from_content,
            "adv_content_from_expression_logits": adv_content_from_expression,
            "gate_values": gate,
        }


class TwoDimensionalEntityTextFeatureClassifier(TwoDimensionalDisentangledFeatureClassifier):
    """Use a content-side entity text encoder in addition to structured features."""

    def __init__(
        self,
        model_name: str = "roberta-large",
        content_feature_dim: int = 0,
        expression_feature_dim: int = 0,
        content_feature_hidden: int = 128,
        expression_feature_hidden: int = 64,
        entity_text_hidden: int = 128,
        joint_hidden: int = 256,
        adversarial_lambda: float = 1.0,
        dropout: float = 0.1,
        entity_text_encoder_mode: str = "shared",
        freeze_entity_text_encoder: bool = False,
        **model_kwargs,
    ):
        nn.Module.__init__(self)
        self.encoder = AutoModel.from_pretrained(model_name, **model_kwargs)
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.content_feature_dim = int(content_feature_dim)
        self.expression_feature_dim = int(expression_feature_dim)
        self.adversarial_lambda = float(adversarial_lambda)
        self.entity_text_encoder_mode = entity_text_encoder_mode
        self.freeze_entity_text_encoder = bool(freeze_entity_text_encoder)
        self.entity_text_feature_marker = nn.Parameter(torch.zeros(1), requires_grad=False)

        if entity_text_encoder_mode not in {"shared", "separate", "separate_frozen"}:
            raise ValueError(
                "entity_text_encoder_mode must be one of: shared, separate, separate_frozen"
            )
        self.content_text_encoder = None
        if entity_text_encoder_mode in {"separate", "separate_frozen"}:
            self.content_text_encoder = AutoModel.from_pretrained(model_name, **model_kwargs)
        if entity_text_encoder_mode == "separate_frozen":
            self.freeze_entity_text_encoder = True
        if self.freeze_entity_text_encoder and self.content_text_encoder is not None:
            for param in self.content_text_encoder.parameters():
                param.requires_grad = False

        self.content_feature_projector = TwoDimensionalFeatureClassifier._make_projector(
            self.content_feature_dim,
            content_feature_hidden,
            dropout,
        )
        self.expression_feature_projector = TwoDimensionalFeatureClassifier._make_projector(
            self.expression_feature_dim,
            expression_feature_hidden,
            dropout,
        )
        self.entity_text_projector = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, entity_text_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        content_extra = content_feature_hidden if self.content_feature_projector is not None else 0
        expression_extra = expression_feature_hidden if self.expression_feature_projector is not None else 0
        content_dim = hidden_size + content_extra + entity_text_hidden
        expression_dim = hidden_size + expression_extra

        self.content_head = nn.Linear(content_dim, 2)
        self.expression_head = nn.Linear(expression_dim, 2)
        self.content_joint_projector = nn.Sequential(
            nn.LayerNorm(content_dim),
            nn.Linear(content_dim, joint_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.expression_joint_projector = nn.Sequential(
            nn.LayerNorm(expression_dim),
            nn.Linear(expression_dim, joint_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.gate_layer = nn.Linear(hidden_size + 4, joint_hidden)
        self.joint_classifier = nn.Linear(hidden_size + joint_hidden + 4, 4)
        self.content_to_expression_adv = nn.Linear(content_dim, 2)
        self.expression_to_content_adv = nn.Linear(expression_dim, 2)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        content_features: torch.Tensor | None = None,
        expression_features: torch.Tensor | None = None,
        content_input_ids: torch.Tensor | None = None,
        content_attention_mask: torch.Tensor | None = None,
        adversarial_lambda: float | None = None,
    ) -> dict[str, torch.Tensor]:
        if content_input_ids is None or content_attention_mask is None:
            raise ValueError("content entity text inputs are required by this model")
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_repr = self.dropout(outputs.last_hidden_state[:, 0, :])
        entity_encoder = self.content_text_encoder if self.content_text_encoder is not None else self.encoder
        if self.freeze_entity_text_encoder and self.content_text_encoder is not None:
            self.content_text_encoder.eval()
            with torch.no_grad():
                entity_outputs = entity_encoder(
                    input_ids=content_input_ids,
                    attention_mask=content_attention_mask,
                )
        else:
            entity_outputs = entity_encoder(
                input_ids=content_input_ids,
                attention_mask=content_attention_mask,
            )
        entity_repr = self.entity_text_projector(
            self.dropout(entity_outputs.last_hidden_state[:, 0, :])
        )

        content_parts = [cls_repr]
        if self.content_feature_projector is not None:
            if content_features is None:
                raise ValueError("content_features are required by this model")
            content_parts.append(self.content_feature_projector(content_features))
        content_parts.append(entity_repr)
        content_repr = torch.cat(content_parts, dim=-1)

        expression_repr = cls_repr
        if self.expression_feature_projector is not None:
            if expression_features is None:
                raise ValueError("expression_features are required by this model")
            expression_repr = torch.cat(
                [cls_repr, self.expression_feature_projector(expression_features)],
                dim=-1,
            )

        content_logits = self.content_head(content_repr)
        expression_logits = self.expression_head(expression_repr)
        content_joint = self.content_joint_projector(content_repr)
        expression_joint = self.expression_joint_projector(expression_repr)
        gate_inputs = torch.cat([cls_repr, content_logits, expression_logits], dim=-1)
        gate = torch.sigmoid(self.gate_layer(gate_inputs))
        fused = gate * content_joint + (1.0 - gate) * expression_joint
        joint_features = torch.cat([cls_repr, fused, content_logits, expression_logits], dim=-1)
        four_way_logits = self.joint_classifier(joint_features)

        grl_scale = self.adversarial_lambda if adversarial_lambda is None else float(adversarial_lambda)
        return {
            "content_logits": content_logits,
            "expression_logits": expression_logits,
            "four_way_logits": four_way_logits,
            "adv_expression_from_content_logits": self.content_to_expression_adv(
                gradient_reverse(content_repr, grl_scale)
            ),
            "adv_content_from_expression_logits": self.expression_to_content_adv(
                gradient_reverse(expression_repr, grl_scale)
            ),
            "gate_values": gate,
        }


class TwoDimensionalFactorizedFeatureClassifier(nn.Module):
    """Routed feature model whose HH/HA/AH/AA logits factor through HART dimensions."""

    def __init__(
        self,
        model_name: str = "roberta-large",
        content_feature_dim: int = 0,
        expression_feature_dim: int = 0,
        content_feature_hidden: int = 128,
        expression_feature_hidden: int = 64,
        dropout: float = 0.1,
        **model_kwargs,
    ):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name, **model_kwargs)
        hidden_size = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.content_feature_dim = int(content_feature_dim)
        self.expression_feature_dim = int(expression_feature_dim)
        self.factorized_marker = nn.Parameter(torch.zeros(1), requires_grad=False)

        self.content_feature_projector = TwoDimensionalFeatureClassifier._make_projector(
            self.content_feature_dim,
            content_feature_hidden,
            dropout,
        )
        self.expression_feature_projector = TwoDimensionalFeatureClassifier._make_projector(
            self.expression_feature_dim,
            expression_feature_hidden,
            dropout,
        )

        content_extra = content_feature_hidden if self.content_feature_projector is not None else 0
        expression_extra = expression_feature_hidden if self.expression_feature_projector is not None else 0
        self.content_head = nn.Linear(hidden_size + content_extra, 2)
        self.expression_head = nn.Linear(hidden_size + expression_extra, 2)

    @staticmethod
    def factorized_four_way_logits(
        content_logits: torch.Tensor,
        expression_logits: torch.Tensor,
    ) -> torch.Tensor:
        content_log_probs = torch.log_softmax(content_logits, dim=-1)
        expression_log_probs = torch.log_softmax(expression_logits, dim=-1)
        return torch.stack(
            [
                content_log_probs[:, 0] + expression_log_probs[:, 0],  # HH
                content_log_probs[:, 0] + expression_log_probs[:, 1],  # HA
                content_log_probs[:, 1] + expression_log_probs[:, 0],  # AH
                content_log_probs[:, 1] + expression_log_probs[:, 1],  # AA
            ],
            dim=-1,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        content_features: torch.Tensor | None = None,
        expression_features: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return HART-factorized logits: content origin x expression origin."""
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_repr = self.dropout(outputs.last_hidden_state[:, 0, :])

        content_repr = cls_repr
        if self.content_feature_projector is not None:
            if content_features is None:
                raise ValueError("content_features are required by this model")
            content_repr = torch.cat(
                [cls_repr, self.content_feature_projector(content_features)],
                dim=-1,
            )

        expression_repr = cls_repr
        if self.expression_feature_projector is not None:
            if expression_features is None:
                raise ValueError("expression_features are required by this model")
            expression_repr = torch.cat(
                [cls_repr, self.expression_feature_projector(expression_features)],
                dim=-1,
            )

        content_logits = self.content_head(content_repr)
        expression_logits = self.expression_head(expression_repr)
        four_way_logits = self.factorized_four_way_logits(content_logits, expression_logits)
        return {
            "content_logits": content_logits,
            "expression_logits": expression_logits,
            "four_way_logits": four_way_logits,
        }


class TwoDimensionalCalibratedFactorizedFeatureClassifier(TwoDimensionalFactorizedFeatureClassifier):
    """Factorized HART logits with a lightweight residual calibrator."""

    def __init__(
        self,
        model_name: str = "roberta-large",
        content_feature_dim: int = 0,
        expression_feature_dim: int = 0,
        content_feature_hidden: int = 128,
        expression_feature_hidden: int = 64,
        dropout: float = 0.1,
        residual_scale: float = 0.5,
        **model_kwargs,
    ):
        super().__init__(
            model_name=model_name,
            content_feature_dim=content_feature_dim,
            expression_feature_dim=expression_feature_dim,
            content_feature_hidden=content_feature_hidden,
            expression_feature_hidden=expression_feature_hidden,
            dropout=dropout,
            **model_kwargs,
        )
        hidden_size = self.encoder.config.hidden_size
        self.residual_scale = float(residual_scale)
        self.factorized_residual_classifier = nn.Linear(hidden_size + 8, 4)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        content_features: torch.Tensor | None = None,
        expression_features: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Return factorized logits plus a small learned four-way residual."""
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls_repr = self.dropout(outputs.last_hidden_state[:, 0, :])

        content_repr = cls_repr
        if self.content_feature_projector is not None:
            if content_features is None:
                raise ValueError("content_features are required by this model")
            content_repr = torch.cat(
                [cls_repr, self.content_feature_projector(content_features)],
                dim=-1,
            )

        expression_repr = cls_repr
        if self.expression_feature_projector is not None:
            if expression_features is None:
                raise ValueError("expression_features are required by this model")
            expression_repr = torch.cat(
                [cls_repr, self.expression_feature_projector(expression_features)],
                dim=-1,
            )

        content_logits = self.content_head(content_repr)
        expression_logits = self.expression_head(expression_repr)
        factorized_logits = self.factorized_four_way_logits(content_logits, expression_logits)
        residual_features = torch.cat(
            [cls_repr, content_logits, expression_logits, factorized_logits],
            dim=-1,
        )
        residual_logits = self.factorized_residual_classifier(residual_features)
        four_way_logits = factorized_logits + self.residual_scale * residual_logits
        return {
            "content_logits": content_logits,
            "expression_logits": expression_logits,
            "factorized_four_way_logits": factorized_logits,
            "four_way_logits": four_way_logits,
        }
