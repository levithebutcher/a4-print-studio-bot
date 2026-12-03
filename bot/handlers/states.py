from aiogram.fsm.state import State, StatesGroup


class PrintBotStates(StatesGroup):
    waiting_back_side = State()
    waiting_pdf_password = State()
    waiting_output_pin = State()
    waiting_name_date_text = State()
    waiting_custom_form_spec = State()
    waiting_preset_search = State()
    waiting_custom_print_size = State()
