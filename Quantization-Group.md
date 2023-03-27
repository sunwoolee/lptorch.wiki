# Quantization Group Type
## forward propagation
* `activ` quantization for activation.
* `shortcut` quantization for activation in shortcut path. In general, shortcut needs more precise data format.
## backward propagation
* `error` quantization for error (activation in feedbackward).
* `shortcut_error` quantization for error in shortcut path.
## parameter
* `weight` quantization for general weight parameters.
* `bias` quantization for bias parameters.
* `grad` quantization for gradient of parameters.
* `master` quantization for master copy of parameters.

# Set Qaunt to Group
```
import lptorch as lp

fp8_format = [5,5,5,5,5,5,5,4,3,2,1,0]
log_format = [1,1,1,1,1,1,1,0]

lp.set_activ_quant(lp.quant.quant(lp.quant.custom_fp_format(fp8_format), room=1, stochastic=False))
lp.set_shortcut_quant(lp.quant.quant(lp.quant.fp_format(exp_bit=6, man_bit=9), stochastic=False))

lp.set_error_quant(lp.quant.quant(lp.quant.custom_fp_format(fp8_format), room=1, stochastic=True))
lp.set_shortcut_error_quant(lp.quant.quant(lp.quant.fp_format(exp_bit=6, man_bit=9), stochastic=True))

lp.set_weight_quant(lp.quant.quant(lp.quant.custom_fp_format(log_format), room=0))
lp.set_bias_quant(lp.quant.quant(lp.quant.linear_format(8), room=0))
lp.set_grad_quant(lp.quant.quant(lp.quant.custom_fp_format(fp8_format), room=2, stochastic=True))
lp.set_master_quant(lp.quant.quant(lp.quant.fp_format(exp_bit=6, man_bit=9), stochastic=True))
```

# Check Quant of Group
```
activ_quant = lp.get_activ_quant()
shortcut_quant = lp.get_shortcut_quant()

error_quant = lp.get_error_quant()
shortcut_error_quant = lp.get_shortcut_error_quant()

weight_quant = lp.get_weight_quant()
bias_quant = lp.get_bias_quant()
grad_quant = lp.get_grad_quant()
master_quant = lp_set_master_quant()
```