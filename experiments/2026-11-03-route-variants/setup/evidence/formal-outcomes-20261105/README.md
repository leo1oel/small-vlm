# Formal outcome evidence

Each arm's `transfer.json` binds every original public file by full byte count and SHA256. `encoding` and `transport_*` describe the SSH transfer. `stored` identifies its repository representation; `stored_encoding` overrides the transport encoding when present.

To stay within repository limits, two complete metric streams are losslessly recompressed with XZ. For `xz-parts`, read the JSON index in `stored`, verify each listed part, concatenate parts in listed order, verify the archive SHA, and decompress XZ. For every encoding, the decompressed bytes must match the original `bytes` and `sha256` fields. No rows, fields, or numeric precision were removed. Original remote files remain unchanged.
