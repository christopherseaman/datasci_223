# Assignment 08 checks

Run `python3 check_assignment.py` or use the final cell in the optional notebook.
The checks read the two runs saved in `output/trace.json`.

| Check | Complete when |
| --- | --- |
| S-104 tool evidence | The shipment lookup supplies S-104 and its policy ID. The next call reads that policy and records its result. |
| S-104 visible model inputs | The next input after each lookup carries forward the original request and all evidence so far. |
| S-104 decision and stop | The model cites S-104 and the policy ID, returns `review`, and stops. |
| S-999 tool evidence | The lookup for S-999 returns the unknown-shipment error. |
| S-999 visible model inputs | The next input carries forward the request and the lookup error. |
| S-999 decision and stop | The model returns `insufficient_evidence` with a null policy ID and stops. |
