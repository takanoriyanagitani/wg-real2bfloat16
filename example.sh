#!/bin/zsh

input1() {
	dd \
		if=/dev/zero \
		bs=1048576 \
		count=127 \
		status=none |
		cat \
			- \
			<(
				dd \
					if=/dev/zero \
					bs=1 \
					count=1048560 \
					status=none
			) \
			<(
				(
					printf '0000 803f'
					printf '0000 0040'
					printf '0000 8040'
					printf '0000 0041'
				) |
					xxd -r -ps
			)
}

input2() {
	dd \
		if=/dev/zero \
		bs=1048576 \
		count=16384 \
		status=none
}

input1 | deno example.mjs | od -t d2
#input2 | \time -l deno example.mjs | dd of=/dev/null bs=1048576 status=progress
