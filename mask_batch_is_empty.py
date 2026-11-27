"""
Mask Batch Is Empty
===================

Returns True if every value of every mask in the batch is at most `threshold`
(by default, if the whole batch is exactly zero).
"""

from comfy_api.latest import io


class MaskBatchIsEmpty(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MaskBatchIsEmpty",
            display_name="Mask Batch Is Empty",
            category="mask/ltxv",
            description="True if every value in the whole mask batch is at most the threshold.",
            inputs=[
                io.Mask.Input("masks"),
                io.Float.Input(
                    "threshold", default=0.0, min=0.0, max=1.0, step=0.001,
                    tooltip="Values at or below this count as empty. 0 = the batch must be "
                            "exactly zero; a small value such as 0.001 ignores faint leftovers "
                            "from resizing, blurring or feathering.",
                ),
            ],
            outputs=[
                io.Boolean.Output(display_name="is_empty"),
            ],
        )

    @classmethod
    def execute(cls, masks, threshold) -> io.NodeOutput:
        return io.NodeOutput(bool((masks.abs() <= threshold).all().item()))
