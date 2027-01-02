import argparse
import json
import os
import sys

def main():
    parser = argparse.ArgumentParser(description="Face Verification System")
    parser.add_argument('--mode', choices=['json', 'folder'], required=True, help="Input mode: 'json' or 'folder'")
    parser.add_argument(
        '--input', required=True,
        help="Path to a manifest file (json mode) or case directory containing role folders "
             "(folder mode; e.g. --input documents finds applicant/primary/ and applicant/compare_with/ inside it)"
    )
    parser.add_argument('--output', default='output.json', help="Path to output JSON file (default: %(default)s in the working directory; the parent directory must already exist)")
    
    args = parser.parse_args()
    if args.output == "":
        parser.error("--output must not be empty")
    if os.path.isdir(args.output):
        parser.error("--output must be a file, not a directory")
    output_parent = os.path.dirname(args.output) or os.curdir
    if not os.path.exists(output_parent):
        parser.error(f"--output directory does not exist: {output_parent}")
    if not os.path.isdir(output_parent):
        parser.error(f"--output parent is not a directory: {output_parent}")
    
    # 1. Initialize Input Handler
    handler = None
    if args.mode == 'json':
        if not os.path.exists(args.input):
            print(f"Error: Input file {args.input} not found.", file=sys.stderr)
            sys.exit(1)
        if not os.path.isfile(args.input):
            print(f"Error: Input for json mode must be a file: {args.input}", file=sys.stderr)
            sys.exit(1)
        if os.path.exists(args.output) and os.path.samefile(args.input, args.output):
            parser.error("--input and --output are the same file, choose a different --output")
        from src.input_handlers.json_handler import JsonInputHandler, JsonInputError
        try:
            handler = JsonInputHandler(args.input)
        except json.JSONDecodeError as exc:
            print(f"Error: Invalid JSON at line {exc.lineno}, column {exc.colno}", file=sys.stderr)
            sys.exit(1)
        except JsonInputError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)
    elif args.mode == 'folder':
        if not os.path.exists(args.input):
            print(f"Error: Input directory {args.input} not found.", file=sys.stderr)
            sys.exit(1)
        if not os.path.isdir(args.input):
            print(f"Error: Input for folder mode must be a directory: {args.input}", file=sys.stderr)
            sys.exit(1)
        from src.input_handlers.folder_handler import FolderInputHandler
        handler = FolderInputHandler(args.input)
        
    # 2. Initialize Engine
    from src.core.engine import VerificationEngine
    engine = VerificationEngine()
    
    # 3. Process
    results = []
    print("Starting Face Verification Pipeline...")
    
    try:
        for applicant in handler.get_applicants():
            applicant_result = engine.process_applicant(applicant)
            results.append(applicant_result)
    except Exception as e:
        print(f"Critical Error during processing: {e}", file=sys.stderr)
        sys.exit(1)
    finally:
        # Cleanup temporary files
        engine.cleanup()

    if not results:
        if args.mode == 'folder':
            hint = "Check your role folders."
        else:
            hint = "Check the applicant keys and comparison_matrix."
        print(f"Error: No applicants found in {args.input}. {hint}", file=sys.stderr)
        sys.exit(1)

    # 4. Output - Organize by role
    applicant_results = []
    co_applicant_results = []
    
    for result in results:
        role = result.get('role', '').lower()  # Normalize to lowercase for comparison
        if role == 'applicant':
            applicant_results.append(result)
        elif 'applicant' in role and role != 'applicant':  # co-applicant, coapplicant1, etc.
            co_applicant_results.append(result)

    if not applicant_results and not co_applicant_results:
        print(
            f'Error: No applicant or co-applicant roles found in {args.input}. '
            'Check that folder or role names use "applicant" or "co-applicant".',
            file=sys.stderr,
        )
        sys.exit(1)

    if len(applicant_results) > 1:
        print("Error: Only one primary applicant is allowed per report.", file=sys.stderr)
        sys.exit(1)

    output_data = {
        'status': 'success',
        'applicant': applicant_results[0] if applicant_results else None,
        'co_applicants': co_applicant_results
    }
    
    with open(args.output, 'w') as f:
        json.dump(output_data, f, indent=2)
        
    print(f"Processing complete. Results saved to {args.output}")


if __name__ == "__main__":
    main()
