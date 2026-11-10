    .section .rodata.nsxv_embedded_model, "a"
    .balign 16
    .global nsxv_embedded_model
nsxv_embedded_model:
    .incbin NSX_FB_MODEL_PATH
    .global nsxv_embedded_model_end
nsxv_embedded_model_end:
    .section .note.GNU-stack, "", %progbits
