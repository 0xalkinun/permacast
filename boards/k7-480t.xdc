# Pins and bitstream settings for the surplus Kintex-7 XC7K480T PCIe card
# (YZCA-00338 / YPCB-00338-1P1, part XC7K480T-2FFG1156I), from community
# reverse-engineering (TiferKing/ypcb_00338_1p1_hack, sirmick/ypcb-00338-1p1).
# Not yet checked on a physical board.

# Prevent YZCA-00338 startup self-reset during GTS release.
set_property BITSTREAM.CONFIG.UNUSEDPIN PULLUP [current_design]
set_property BITSTREAM.GENERAL.COMPRESS TRUE [current_design]

# 50 MHz single-ended system clock.
# (200 MHz differential clocks are on AH28/AH27 and G25/G26 for MMCM use.)
set_property -dict { PACKAGE_PIN AA28 IOSTANDARD LVCMOS33 } [get_ports clk]
create_clock -add -name sys_clk -period 20.000 [get_ports clk]

# Hardware reset hold-off pin (driven high by top.v).
set_property -dict { PACKAGE_PIN AC24 IOSTANDARD LVCMOS33 } [get_ports ac24]

# User status LEDs (verify bank VCCO voltage on your board revision: 1.8V vs 3.3V).
set_property -dict { PACKAGE_PIN M30 IOSTANDARD LVCMOS18 } [get_ports led_green]
set_property -dict { PACKAGE_PIN N30 IOSTANDARD LVCMOS18 } [get_ports led_yellow]
set_property -dict { PACKAGE_PIN P30 IOSTANDARD LVCMOS18 } [get_ports led_red]

# External 3.3V USB-UART pins: map to verified spare header/GPIO pins on your
# card revision before flashing (YZCA-00338 has no onboard USB-UART bridge).
# set_property -dict { PACKAGE_PIN <RX_PIN> IOSTANDARD LVCMOS33 PULLUP true } [get_ports rx]
# set_property -dict { PACKAGE_PIN <TX_PIN> IOSTANDARD LVCMOS33 } [get_ports tx]
