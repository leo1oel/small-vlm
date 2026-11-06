# Review storage

The two input manifests are gzip-compressed only in Git review storage. The adjacent reference receipts bind the exact original filename, bytes and SHA256 used by the deployed workers. Decompress to the original filename in a new directory before validating a copied package. Config source hashes bind the raw bytes. The remote package and every scientific source remain unchanged.
