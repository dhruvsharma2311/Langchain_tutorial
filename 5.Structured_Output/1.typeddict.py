from typing import TypedDict

class Person(TypedDict):

    name: str
    age: int

# defining a new dictionary using Person class
new_person = {'name':'nitish','age':32}
x = Person(new_person)

# printing the dictionary
print(x)