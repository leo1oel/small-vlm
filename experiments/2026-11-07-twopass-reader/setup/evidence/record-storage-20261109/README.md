# Public record storage

Six large input-manifest copies in the Git record are stored as lossless `.json.gz` files. The deployed manifests, configs, jobs and all scientific inputs are unchanged. The original Git blobs and local backups remain retained.

`compression.json` binds each original path, original byte count and SHA256 to its stored gzip path, byte count and SHA256. Decompress the selected file into a separate inspection directory before using its original name; its decompressed bytes must match the recorded original SHA256. Existing source hashes refer to those unchanged decompressed bytes.

The local reporting helper accepts either the original raw record or its verified gzip representation and rejects an ambiguous pair, corrupt gzip or a mismatching original SHA256. Eight CPU fixtures passed. No runner, runtime, dataset, checkpoint, metric, upload or submission is changed by this storage operation.
