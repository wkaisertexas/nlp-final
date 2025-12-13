#!/bin/bash

echo "Dispatching entropy computation job..."
JOB_ID=$(sbatch run_entropy.slurm | awk '{print $4}')

if [ -z "$JOB_ID" ]; then
    echo "Failed to submit job."
    exit 1
fi

echo "Job submitted successfully with ID: $JOB_ID"
echo "Monitor output with: tail -f entropy_$JOB_ID.log"
