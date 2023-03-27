# Binary Format
>`CLASS` lptorch.quant.binary_format()
<br/><br/>quantize data into $\pm scale factor$
```
lptorch.quant.binary_format()
```
# Linear Format
>`CLASS` lptorch.quant.linear_format(_bit_num_)
<br/><br/>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;`bit_num` is bit width of quantized value  
<br/>quantize data into $int \times scale factor$ where $-2^{bit num-1} \leq int \leq 2^{bit num-1}-1$
```
lptorch.quant.linear_format(16) # int16
lptorch.quant.linear_format(8) # int8
lptorch.quant.linear_format(4) # int4
```
# Floating Point Format
>`CLASS` lptorch.quant.fp_format(_exp_bit_, _man_bit_, _bias=None_)
<br/><br/>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;`exp_bit` is bit width of exponent  
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;`man_bit` is bit width of mantissa  
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;`bias` is exponent bias (default: $2^{exp bit-1}-1$)  
<br/>quantize data into $(1 + \frac{mantissa}{2^{man bit}}) \times 2^{exponent - bias}$   
```
lptorch.quant.fp_format(8,23) # fp32
lptorch.quant.fp_format(5,10) # fp16
lptorch.quant.fp_format(8,7) # bf16
```
# Custom Floating Point Format
>`CLASS` lptorch.quant.custom_fp_format(_man_)
<br/><br/>
&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;`man` is list of mantissa  
<br/>Each element of `man` means number of valid bits and position of element means digit.  
If you want to use 8-bit sign and magnitude format, `man` is [7,6,5,4,3,2,1,0].
![Appendix](https://user-images.githubusercontent.com/51154256/227873529-27432bae-3519-4f04-82d8-f9b6fffb7da2.jpg)
`Reference:`https://openreview.net/forum?id=3HJOA-1hb0e

```
lptorch.quant.custom_fp_format([4,4,4,4,4,4,4,4,4,4,4,4,4,4,4,3,2,1,0]) # FP8 (4-bit exp, 3-bit man)
lptorch.quant.custom_fp_format([5,5,5,5,5,5,5,4,3,2,1,0]) # FP8 (3-bit exp, 4-bit man)
lptorch.quant.custom_fp_format([1,1,1,1,1,1,1,0]) # FP4 (3-bit exp, 0-bit man)
lptorch.quant.custom_fp_format([1,1,2,3,4,5,6,6,5,4,3,2,1,0]) # 8-bit posit
lptorch.quant.custom_fp_format([6,6,5,5,4,4,3,3,2,2,1,1]) # 8-bit float-fix
```
