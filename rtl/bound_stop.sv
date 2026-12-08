// Unsigned fixed-point partition bounds, common positive scale.
// Host MUST round omitted weights upward and seen weights downward.
// Saturation is NOT safe for omitted mass: flag overflow, force continue.
module bound_stop #(
  parameter int W=48, P=16
)(input logic clk, rst_n, clear,
  input logic in_valid, in_seen,
  input logic [W-1:0] weight,
  input logic [P-1:0] eps_num, eps_den,
  output logic [W-1:0] omit_sum, seen_sum,
  output logic overflow, stop);
  logic [W:0] ext;
  logic [W+P-1:0] lhs, rhs;
  logic [P-1:0] remain;
  always_comb begin
    ext={1'b0,(in_seen?seen_sum:omit_sum)}+{1'b0,weight};
    remain=eps_den-eps_num;
    lhs=omit_sum*remain;
    rhs=seen_sum*eps_num;
    stop=!overflow && !in_valid && eps_den!=0 && eps_num<eps_den && seen_sum!=0 && lhs<=rhs;
  end
  always_ff @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin omit_sum<='0;seen_sum<='0;overflow<=1'b0;end
    else if (clear) begin omit_sum<='0;seen_sum<='0;overflow<=1'b0;end
    else if (in_valid) begin
      if (ext[W]) overflow<=1'b1;
      if (in_seen) seen_sum<=ext[W-1:0]; else omit_sum<=ext[W-1:0];
    end
  end
endmodule
