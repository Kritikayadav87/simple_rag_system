Cyfuture Manual Chatbot
This project is a tool that lets you ask questions about the Cyfuture Employee Manual and get answers directly from the document. It works by searching for the right part of the manual and using an AI to summarize the answer for you.

What it does
Reads the Manual: It extracts text from the PDF and breaks it into small, readable pieces.

Smart Overlapping: When it cuts the text into pieces, it keeps a bit of the previous piece so that no information is lost in the middle of a sentence.

Remembers the Conversation: It keeps track of what you just asked, so you can ask follow-up questions without repeating yourself.

Fast Loading: It saves the manual into a local database folder. The next time you run it, it loads instantly because it doesn't have to read the PDF all over again.

Folder Structure
main.py: The actual code that runs the chatbot.

data/: The folder where there is PDF manual.

chroma_db/: A folder the code creates to store the "memory" of the manual.

.env: A private file for API key so it stays safe.

requirements.txt: A list of the Python tools needed to run this.

Security Note
I have set up a .gitignore file so that your private API key and the database folder are not uploaded to GitHub. This keepscrede ntials safe and the repository clean.