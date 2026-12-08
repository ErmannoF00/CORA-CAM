`timescale 1ns/1ps
module tb;
logic clk=0;always #5 clk=~clk;
logic rst_n=0, clear=0, in_valid=0, in_seen=0;
logic [15:0] weight;logic [7:0] eps_num=5,eps_den=100;
wire [15:0] omit_sum,seen_sum;wire overflow,stop;
bound_stop #(.W(16),.P(8)) dut(.*);
task add(input logic seen,input logic [15:0] w);
 @(negedge clk);in_seen=seen;weight=w;in_valid=1;@(negedge clk);in_valid=0;#1;
endtask
initial begin
 #11;rst_n=1;add(1,1000);add(0,50);if(!stop)$fatal(1,"expected stop");
 add(0,10);if(stop)$fatal(1,"expected continue");add(0,65535);if(!overflow||stop)$fatal(1,"overflow must fail closed");
 @(negedge clk);clear=1;@(negedge clk);clear=0;#1;if(overflow||stop)$fatal(1,"clear");$display("PASS");$finish;
end
endmodule
