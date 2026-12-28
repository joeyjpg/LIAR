#!/usr/bin/env python3
import json
import os
import sys

def convert_cai_to_custom():
    # Check for input and output arguments
    if len(sys.argv) < 3:
        print("Usage: ./convert.py <input_file.jsonl> <output_file.json>")
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]
    
    # Explicitly ask for the character name as requested
    char_name = input(f"Enter the character name for this chat: ")
    
    history = []
    user_name = input("And the user name: ") # Default

    if not os.path.exists(input_path):
        print(f"Error: File '{input_path}' not found.")
        sys.exit(1)

    try:
        with open(input_path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                
                data = json.loads(line)
                
                # If 'mes' is missing, it's the metadata header 
                if 'mes' not in data:
                    if 'user_name' in data:
                        pass
                    continue
                
                # Convert Tavern's 'is_user' boolean to your 'role' format 
                role = "user" if data.get("is_user") else "assistant"
                
                history.append({
                    "role": role,
                    "content": data["mes"]
                })

        # Build the final JSON structure
        final_output = {
            "char_name": char_name,
            "user_name": user_name,
            "history": history
        }

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(final_output, f, indent=4)

        print(f"Successfully converted '{input_path}' to '{output_path}'")

    except Exception as e:
        print(f"An error occurred during conversion: {e}")
        sys.exit(1)

if __name__ == "__main__":
    convert_cai_to_custom()
