/*
 * Weight memory: 3 columns x 4 Int7+1 bytes.
 *
 * Each byte {select, value[6:0]} covers TWO dense weight positions
 * (contraction steps k=2j and k=2j+1 of column c): value sits at
 * k = 2j + select, the other position is zero. 12 bytes encode a dense
 * 8x3 weight matrix -- the 2x storage saving of the Int7+1 format.
 *
 * Read out through a SINGLE port, addressed by (col, slot) -- same
 * rationale as memory_a.v: the time-multiplexed single PE only needs
 * one column's byte at a time. Output is 0 when not enabled (byte 0
 * decodes to value 0 -> product 0, belt and braces).
 */

`default_nettype none

module memory_b (
    input  wire        clk,
    input  wire        write_enable,
    input  wire [1:0]  write_line,      // column 0..2
    input  wire [1:0]  write_elem,      // pair slot 0..3
    input  wire [7:0]  data_in,
    input  wire        read_enable,
    input  wire [1:0]  read_col,        // column 0..2
    input  wire [1:0]  read_pair,       // slot 0..3
    output wire [7:0]  data_out         // one Int7+1 byte
);

    reg [7:0] mem [0:2][0:3];

    always @(posedge clk) begin
        if (write_enable && write_line < 2'd3)
            mem[write_line][write_elem] <= data_in;
    end

    assign data_out = read_enable ? mem[read_col][read_pair] : 8'd0;

endmodule
