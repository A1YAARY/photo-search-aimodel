import json
from dotenv import load_dotenv
load_dotenv()


from lambda_function import lambda_handler 

def test_lambda():
    
    test_event = {
        "body": json.dumps({
            "s3_key": "events/photosearch-m-test/jaipur-2026__RaceDay-20Video-DCIM-100MSDCF-DSC04419.JPG",
             "event_code":"test"
        })
    }

    
    context = {}

    print("🚀 Testing Lambda...\n")

    response = lambda_handler(test_event, context)

    print("Response:")
    print(json.dumps(response, indent=2))


if __name__ == "__main__":
    test_lambda()
