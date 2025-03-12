import csv
import json

from genson import SchemaBuilder

# Function to convert a CSV to JSON
# Takes the file paths as arguments

def make_json(csvFilePath, jsonFilePath):
    # create a dictionary
    records = []

    # Open a csv reader called DictReader
    with open(csvFilePath, encoding='utf-8') as csvf:
        csvReader = csv.DictReader(csvf)

        # Convert each row into a dictionary
        # and add it to data
        row_number = 0
        for rows in csvReader:
            # ind = rows.pop('')
            # rows['ind'] = ind
            records.append(rows)
            row_number += 1
    data = {'records': records}
    # Open a json writer, and use the json.dumps()
    # function to dump data
    with open(jsonFilePath, 'w', encoding='utf-8') as jsonf:
        jsonf.write(json.dumps(data, indent=4))

    # return json.dumps(data, indent=4)
    return data


def make_json_schema(filename: str):
    builder = SchemaBuilder()
    with open(filename, 'r') as f:
        datastore = json.load(f)
        builder.add_object(datastore )

    return builder.to_schema()

